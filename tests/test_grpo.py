"""The losses: values from the book, cases that tell rules apart, and the direction of every gradient."""
import copy

import pytest
import torch

from discerning_llms.rl.advantages import group_advantages
from discerning_llms.rl.grpo import (clipped_loss, exact_kl, grpo_loss, paper_kl, policy_gradient_loss, probability_ratio,
                                     sampled_kl)
from discerning_llms.rl.logprobs import score_answers
from discerning_llms.rl.rollouts import Rollout

REWARDS = torch.tensor([1.0, 1.0, 0.0, 0.0])
NEW = torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677])                       # the book's example
OLD = torch.tensor([-10.9243, -20.3546, -14.6130, -23.3677])
GROUP = [Rollout((5, 6), answer, "", True) for answer in [(7, 8), (9,), (10, 11, 12), (13, 14)]]


def test_policy_gradient_loss_of_the_book():
    assert policy_gradient_loss(NEW, group_advantages(REWARDS)).item() == pytest.approx(-2.5764, abs=5e-5)


def test_ratios_and_clipped_loss_of_the_book():
    assert probability_ratio(NEW, OLD).tolist() == pytest.approx([20.0855, 1.2214, 0.1353, 1.0], abs=5e-4)
    for rule in ("printed", "older"):
        assert clipped_loss(NEW, OLD, group_advantages(REWARDS), 10.0, rule).item() == pytest.approx(-2.3998, abs=5e-4)


def test_a_case_that_separates_the_two_clipping_rules():
    """A bad answer became 20 times more likely. The printed rule keeps the full penalty, the older rule limits it."""
    ratio, advantages = torch.tensor([0.05, 0.05, 20.0, 1.0]), group_advantages(REWARDS)
    assert clipped_loss(ratio.log(), torch.zeros(4), advantages, 10.0).item() == pytest.approx(4.5242, abs=5e-4)
    assert clipped_loss(ratio.log(), torch.zeros(4), advantages, 10.0, "older").item() == pytest.approx(2.5760, abs=5e-4)


def test_the_gradient_raises_good_answers_and_lowers_bad_ones():
    new = NEW.clone().requires_grad_(True)
    policy_gradient_loss(new, group_advantages(REWARDS)).backward()
    assert (new.grad[:2] < 0).all() and (new.grad[2:] > 0).all()                    # the optimizer moves against the gradient
    assert new.grad.tolist() == pytest.approx([-0.2165, -0.2165, 0.2165, 0.2165], abs=1e-4)          # −advantage / 4


def test_advantages_never_receive_a_gradient():
    new, advantages = NEW.clone().requires_grad_(True), torch.tensor([1.0, 0.0, -1.0, 0.0], requires_grad=True)
    policy_gradient_loss(new, advantages).backward()
    clipped_loss(new, OLD, advantages, 0.2).backward()
    assert advantages.grad is None


def test_before_the_first_update_both_losses_have_the_same_gradient():
    """The loss values differ, 0 against −2.58, yet they teach the same. The value of the loss says little."""
    advantages, gradients = group_advantages(REWARDS), []
    for loss in (lambda x: policy_gradient_loss(x, advantages), lambda x: clipped_loss(x, NEW, advantages, 0.2)):
        new = NEW.clone().requires_grad_(True)
        value = loss(new)
        value.backward()
        gradients.append(new.grad)
    assert value.item() == pytest.approx(0, abs=1e-6) and torch.allclose(*gradients, atol=1e-6)


@pytest.mark.parametrize("ratio, advantage, has_gradient", [
    (1.5, 1.0, False),                       # a good answer has gained enough
    (0.5, 1.0, True),                        # a good answer lost: always repair
    (0.5, -1.0, False),                      # a bad answer has lost enough
    (1.5, -1.0, True),                       # a bad answer gained: always repair
])
def test_clipping_stops_only_moves_in_the_wanted_direction(ratio, advantage, has_gradient):
    new = torch.tensor([ratio]).log().requires_grad_(True)
    clipped_loss(new, torch.zeros(1), torch.tensor([advantage]), clip=0.2).backward()
    assert (new.grad.abs().item() > 0) is has_gradient


def test_a_range_of_ten_has_no_lower_limit():
    """The script's setting clamps to −9 … 11. Ratios are positive, so only the upper limit can act."""
    advantages, tiny = torch.tensor([-1.0]), torch.tensor([-50.0])
    assert clipped_loss(tiny, torch.zeros(1), advantages, 10.0).item() == pytest.approx(0, abs=1e-6)
    new = torch.tensor([-1.0], requires_grad=True)
    clipped_loss(new, torch.zeros(1), advantages, 10.0).backward()
    assert new.grad.item() > 0


def models(toy_model, drift):
    policy = copy.deepcopy(toy_model)
    if drift:
        with torch.no_grad():
            policy.out_head.weight += drift * torch.randn_like(policy.out_head.weight, generator=torch.Generator().manual_seed(3))
    return policy, toy_model


def test_all_kl_terms_are_zero_for_equal_models(toy_model):
    policy, reference = models(toy_model, 0)
    with torch.no_grad():
        a, b = (score_answers(m, GROUP, keep_distribution=True) for m in (policy, reference))
    assert sampled_kl(a.total, b.total).item() == 0 and paper_kl(a, b).item() == 0
    assert exact_kl(a, b).item() == pytest.approx(0, abs=1e-6)


def gradient_size(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)


def test_only_the_sampled_kl_pushes_when_the_models_are_equal(toy_model):
    policy, reference = models(toy_model, 0)
    with torch.no_grad():
        fixed = score_answers(reference, GROUP, keep_distribution=True)
    size = {}
    for name, distance in (("sampled", lambda new: sampled_kl(new.total, fixed.total)), ("paper", lambda new: paper_kl(new, fixed)),
                           ("exact", lambda new: exact_kl(new, fixed))):
        size[name] = gradient_size(policy, distance(score_answers(policy, GROUP, keep_distribution=True)))
    assert size["sampled"] > 1 and size["paper"] == 0 and size["exact"] < 1e-3 * size["sampled"]


@pytest.mark.parametrize("distance_to", [exact_kl, paper_kl])
def test_the_other_two_are_positive_and_pull_back(toy_model, distance_to):
    policy, reference = models(toy_model, 0.3)
    with torch.no_grad():
        fixed = score_answers(reference, GROUP, keep_distribution=True)
    optimizer, seen = torch.optim.SGD(policy.parameters(), lr=0.01), []
    for _ in range(20):
        distance = distance_to(score_answers(policy, GROUP, keep_distribution=True), fixed)
        seen.append(distance.item())
        optimizer.zero_grad()
        distance.backward()
        optimizer.step()
    assert seen[0] > 0 and seen[-1] < 0.5 * seen[0]


def test_the_sampled_kl_can_be_negative():
    """Unlike a real divergence. For answers the reference likes better than the model, the estimate drops below zero."""
    assert sampled_kl(torch.tensor([-5.0]), torch.tensor([-3.0])).item() == -2.0


def test_the_expected_gradient_of_the_sampled_kl_is_zero_even_after_drift():
    """All four tokens of one step, weighted with the policy's own probabilities, so nothing is left to chance."""
    logits = torch.tensor([2.0, 0.5, -1.0, 0.0], requires_grad=True)
    reference = torch.zeros(4).log_softmax(-1)
    logp = logits.log_softmax(-1)
    expected_sampled = (logp.exp().detach() * (logp - reference)).sum()               # sampling treats its own odds as fixed
    exact = (logp.exp() * (logp - reference)).sum()
    assert expected_sampled.item() == pytest.approx(exact.item())                     # the same value …
    first, = torch.autograd.grad(expected_sampled, logits, retain_graph=True)
    second, = torch.autograd.grad(exact, logits)
    assert first.abs().max().item() < 1e-6 and second.abs().max().item() > 0.1        # … but only one of them pulls back


def test_the_kl_of_the_paper_measures_one_direction_and_pulls_in_the_other():
    """Its expected value is KL(new, reference). Its expected gradient is the one of KL(reference, new). Both are 0 only at the reference."""
    logits, reference = torch.tensor([2.0, 0.5, -1.0, 0.0], requires_grad=True), torch.tensor([0.3, 0.1, 0.4, 0.2]).log()
    logp = logits.log_softmax(-1)
    gap = reference - logp
    expected = (logp.exp().detach() * (gap.exp() - gap - 1)).sum()
    assert expected.item() == pytest.approx((logp.exp() * (logp - reference)).sum().item(), abs=1e-6)
    first, = torch.autograd.grad(expected, logits, retain_graph=True)
    second, = torch.autograd.grad((reference.exp() * (reference - logp)).sum(), logits)
    assert first.tolist() == pytest.approx(second.tolist(), abs=1e-6) and first.abs().max().item() > 0.1


def test_loss_parts_add_up_and_missing_inputs_are_named(toy_model):
    with torch.no_grad():
        scores = score_answers(toy_model, GROUP, keep_distribution=True)
    advantages = group_advantages(REWARDS)
    plain = grpo_loss(scores, advantages)
    assert plain.total == plain.policy and plain.kl == 0
    full = grpo_loss(scores, advantages, old=scores.total, clip=10.0, reference=scores, kl="sampled", kl_weight=0.02)
    assert full.total.item() == pytest.approx((full.policy + full.kl).item())
    moved = score_answers(models(toy_model, 0.3)[0], GROUP)
    assert grpo_loss(moved, advantages, reference=scores, kl="paper", kl_weight=0.5).kl.item() == pytest.approx(0.5 * paper_kl(moved, scores).item())
    with pytest.raises(ValueError, match="wrote the answers"):
        grpo_loss(scores, advantages, clip=0.2)
    with pytest.raises(ValueError, match="reference"):
        grpo_loss(scores, advantages, kl="exact", kl_weight=0.1)
    with pytest.raises(ValueError, match="keep_distribution"):
        exact_kl(score_answers(toy_model, GROUP), score_answers(toy_model, GROUP))
    with pytest.raises(ValueError, match="unknown clipping rule"):
        clipped_loss(NEW, OLD, advantages, 0.2, "mine")


def test_equal_rewards_give_no_gradient(toy_model):
    """Exercise 6.2 at the level of the weights."""
    policy, _ = models(toy_model, 0)
    loss = grpo_loss(score_answers(policy, GROUP), group_advantages(torch.ones(4)))
    assert gradient_size(policy, loss.total) == 0


def test_upstream_computes_the_same_loss_and_gradient(toy_model, toy_tokenizer, monkeypatch):
    """The author's own function on our sampled answers. Runs only where the book's package is installed."""
    theirs = pytest.importorskip("reasoning_from_scratch.ch06", reason="the book's package is optional: "
                                 "pip install git+https://github.com/rasbt/reasoning-from-scratch@v1.0")
    from reasoning_from_scratch.ch07 import sequence_logprob_and_entropy
    prompt = tuple(toy_tokenizer.encode("7+5="))
    texts = ["\\boxed{12}", "\\boxed{2}", "so 12", "\\boxed{12} now"]
    group = [Rollout(prompt, (*toy_tokenizer.encode(text), toy_tokenizer.stop_id), text, True) for text in texts]
    waiting = iter(group)
    monkeypatch.setattr(theirs, "sample_response", lambda **_: (
        lambda one: (torch.tensor(one.ids), len(one.prompt_ids), one.text))(next(waiting)))
    monkeypatch.setattr(theirs, "render_prompt", lambda text: text)
    mine, yours = copy.deepcopy(toy_model), copy.deepcopy(toy_model)
    result = theirs.compute_grpo_loss(yours, toy_tokenizer, {"problem": "7+5=", "answer": "12"}, "cpu", num_rollouts=4)
    result["loss_tensor"].backward()
    scores = score_answers(mine, group, toy_tokenizer.pad_id)
    loss = grpo_loss(scores, group_advantages(torch.tensor([1.0, 0.0, 0.0, 1.0])))
    loss.total.backward()
    assert result["rewards"] == [1.0, 0.0, 0.0, 1.0] and loss.total.item() == pytest.approx(result["loss"], rel=1e-5)
    for a, b in zip(mine.parameters(), yours.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-5)
    for row, one in enumerate(group):
        total, entropy = sequence_logprob_and_entropy(yours, torch.tensor(one.ids), len(prompt))
        assert scores.total[row].item() == pytest.approx(total.item(), abs=1e-4)
        assert scores.mean_entropy[row].item() == pytest.approx(entropy.item(), abs=1e-5)
