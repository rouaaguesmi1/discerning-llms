"""The search: the formula by hand, and questions whose answer we know."""
import math

import pytest

from study import kb, search
from study.search import Document, Index


@pytest.fixture(scope="module")
def concepts() -> Index:
    return Index(search.concept_documents())


def test_the_formula_by_hand():
    index = Index([Document("x", "", "", "clip clip ratio"), Document("x", "", "", "ratio"), Document("x", "", "", "reward ratio model token")])
    hit = index.search("clip")[0]
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    average = (3 + 1 + 4) / 3
    assert hit.score == pytest.approx(idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / average)))
    assert [h.document.text for h in index.search("ratio")][0] == "ratio", "the shortest text wins when all contain the word once"
    assert index.idf("ratio") < index.idf("clip"), "a word in every text says little"


def test_a_word_in_the_title_counts_four_times():
    index = Index([Document("x", "clipping", "", ""), Document("x", "", "", "clipping of a ratio")])
    assert index.counts[0]["clip"] == 4 and index.counts[1]["clip"] == 1
    assert index.search("clipping")[0].document.title == "clipping"


@pytest.mark.parametrize("words", [
    "sampling samples sampled sample", "clipping clipped clips clip", "distillation distilled distilling distill", "evaluate evaluation evaluating evaluates",
    "losses loss", "policies policy", "boxes boxed box", "truncated truncation truncate", "embedding embeddings embedded", "biases bias", "verifiers verifier"])
def test_forms_of_a_word_share_a_stem(words):
    assert len({search.stem(word) for word in words.split()}) == 1


@pytest.mark.parametrize("a, b", [("loss", "lose"), ("policy", "police"), ("token", "tokenizer"), ("reason", "reward")])
def test_different_words_stay_apart(a, b):
    assert search.stem(a) != search.stem(b)


def test_every_name_leads_to_its_concept(concepts):
    for concept in kb.concepts():
        for name in (concept.term, *concept.also):
            assert concepts.search(name)[0].document.title == concept.term, name


@pytest.mark.parametrize("question, wanted", [
    ("why is the loss negative", "Policy-gradient loss"),
    ("does the model lie about its reasoning", "Faithfulness of written thoughts"),
    ("how sure is the accuracy", "Confidence interval"),
    ("majority of the answers", "Self-consistency"),
    ("all rewards are equal", "Silent group"),
    ("cheating on the reward", "Reward hacking"),
    ("test data in the training set", "Contamination"),
    ("vram", "Memory budget"),
    ("oom during training", "Training memory"),
    ("ppo", "Clipping"),
    ("compare two methods on the same problems", "Paired comparison"),
    ("product of many probabilities", "Underflow"),
    ("half precision", "bfloat16"),
    ("answers of different length in one batch", "Padding"),
    ("letters A B C D", "Position bias"),
    ("rating of chess players", "Elo rating"),
    ("which token ends the answer", "Stop token"),
    ("learning from a larger model", "Distillation"),
    ("thoughts of earlier messages", "Old thoughts in the history"),
    ("user writes special tokens into the message", "Forged format marks"),
])
def test_questions_find_their_concept(concepts, question, wanted):
    query, _ = concepts.repair(question)
    found = [hit.document.title for hit in concepts.search(query, top=4)]
    assert wanted in found, found


@pytest.mark.parametrize("typed, meant", [("temprature", "temperature"), ("distilation", "distillation"), ("entorpy", "entropy"), ("advantge", "advantage"), ("bfloat61", "bfloat16"),
                                          ("tokeniser", "tokenizer"), ("caliberation", "calibration"), ("nucleous", "nucleus")])
def test_typing_mistakes_are_repaired(concepts, typed, meant):
    assert concepts.repair(f"what is {typed}")[1] == [(typed, meant)]


def test_right_words_are_left_alone(concepts):
    for question in ("why is the loss negative", "vram", "KL divergence", "top-p 0.9"):
        assert concepts.repair(question) == (question, [])


def test_unknown_words_are_reported(concepts):
    assert concepts.unknown("quantization of the zebra weights") == ["quantization", "zebra"]
    assert concepts.search("zebra") == []


def test_the_explanation_adds_up(concepts):
    index = search.everything(["concepts", "code"])
    for query in ("reward hacking", "cheating", "silent group"):
        for hit in index.search(query):
            assert hit.score == pytest.approx(sum(part[3] for part in hit.parts) + hit.bonus)
    lines = "\n".join(search.explanation(index.search("cheating")[0], index, "cheating"))
    assert "half the points" in lines and "hacking" in lines


def test_the_whole_corpus(capsys):
    assert {document.kind for document in search.everything().documents} == {"concept", "card", "notebook", "document", "resource", "code"}
    assert search.main(["silent", "group", "--top", "3", "--explain"]) == 0
    assert "Silent group" in capsys.readouterr().out
    assert search.main(["xyzzyx", "--in", "concepts"]) == 1
    assert 'Nothing contains "xyzzyx"' in capsys.readouterr().out
