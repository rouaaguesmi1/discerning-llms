# Resources

Videos, articles, papers, code and data, sorted by chapter. Each line says why it is on the list.

We opened every link on 2026-12-25 and compared its title. The list lives in [study/resources.json](../study/resources.json). [scripts/build_study_assets.py](../scripts/build_study_assets.py) writes this page, so please change the list and not the page.

## The whole book

- [Build a Reasoning Model (From Scratch)](https://www.manning.com/books/build-a-reasoning-model-from-scratch), Sebastian Raschka, 2026. The book this project follows. Read the chapter first, then come here.
- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch), Sebastian Raschka, 2025. The official code, with scripts, logs and errata. Apache-2.0.
- [Companion page of the book](https://sebastianraschka.com/reasoning-from-scratch/), Sebastian Raschka. The author's own overview of the book, videos and articles.
- [Build A Reasoning Model (From Scratch), all eight videos](https://www.youtube.com/playlist?list=PLfrHAQCRxtUs), Sebastian Raschka, 2026. The free video course by the author, one video per chapter.

## Chapter 1

**Watch**

- [Motivation & Code Setup](https://www.youtube.com/watch?v=Kh9mqTzjuEQ), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms), Sebastian Raschka, 2025. Four ways to build a reasoning model, with DeepSeek-R1 as the running example.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), DeepSeek-AI, 2025. Showed openly that verifiable rewards alone can produce step-by-step reasoning, and that small models can learn it from the traces.
- [Introducing OpenAI o1](https://openai.com/index/introducing-openai-o1-preview/), OpenAI, 2024. The announcement that made reasoning models a category.
- [The Illusion of Thinking](https://machinelearning.apple.com/research/illusion-of-thinking), Parshin Shojaee et al., 2025. Puzzles whose difficulty can be turned up, and where reasoning models break down.
- [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388), Miles Turpin et al., 2023. Written reasoning can leave out what really decided the answer.
- [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702), Tamera Lanham et al., 2023. Tests that change the written steps and watch whether the answer follows.

## Chapter 2

**Watch**

- [Loading a Base Model, Text Generation, and KV Caching](https://www.youtube.com/watch?v=BJua0yjO5dk), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms), Sebastian Raschka, 2025. The cache in small steps, from the naive loop to a faster version.
- [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch), Sebastian Raschka, 2025. A walk through the architecture used in the book.
- [Qwen3: Think Deeper, Act Faster](https://qwen.ai/blog?id=qwen3), Qwen team, 2025. Model sizes and benchmark results from the makers.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), An Yang et al., 2025. How the base and reasoning variants were trained.
- [PyTorch in One Hour](https://sebastianraschka.com/teaching/pytorch-1h), Sebastian Raschka, 2025. Tensors, gradients and training loops, if PyTorch is new to you.
- [BPE Tokenizer From Scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html), Sebastian Raschka, 2025. Where the odd pieces of words come from.

**Download**

- [rasbt/qwen3-from-scratch](https://huggingface.co/rasbt/qwen3-from-scratch), Sebastian Raschka, 2025. The weights of the base and the reasoning variant with their tokenizers, 1.5 GB each. Apache-2.0.

## Chapter 3

**Watch**

- [The Verifier for Evaluation and RL with Verifiable Rewards](https://www.youtube.com/watch?v=JQJ_8_jSAoY), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Understanding the 4 Main Approaches to LLM Evaluation (From Scratch)](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches), Sebastian Raschka, 2025. Multiple choice, verifiers, leaderboards and judges, side by side.
- [Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874), Dan Hendrycks et al., 2021. Where the problems and their five levels come from.
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050), Hunter Lightman et al., 2023. Source of the MATH-500 split, and a case for checking steps instead of results.
- [Evaluating Mathematical Reasoning Beyond Accuracy](https://arxiv.org/abs/2404.05692), Shijie Xia et al., 2024. Grades the steps too, which our verifier cannot do.
- [xVerify: Efficient Answer Verifier for Reasoning Model Evaluations](https://arxiv.org/abs/2504.10481), Ding Chen et al., 2025. A small model as the verifier, for answers that rules cannot compare.
- [Probable Inference, the Law of Succession, and Statistical Inference](https://doi.org/10.1080/01621459.1927.10502953), Edwin B. Wilson, 1927. The interval we print next to every accuracy.
- [Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages](https://doi.org/10.1007/bf02295996), Quinn McNemar, 1947. The test for two methods on the same problems.

**Use**

- [SymPy introductory tutorial](https://docs.sympy.org/latest/tutorials/intro-tutorial/index.html), SymPy team. The library that decides whether two expressions are equal.

**Download**

- [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), Hugging Face H4, 2024. The 500 test problems of all our experiments, chosen by the authors of “Let's Verify Step by Step”. The page names no license.

## Chapter 4

**Watch**

- [Inference Scaling 1 (Temperature, Top-p, Self-Consistency)](https://www.youtube.com/watch?v=t5y-kS9nNxU), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903), Jason Wei et al., 2022. Worked examples in the prompt make large models write steps.
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916), Takeshi Kojima et al., 2022. One added sentence is enough, without examples.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), Ari Holtzman et al., 2019. Introduced top-p sampling, and shows why the most likely text is dull.
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171), Xuezhi Wang et al., 2022. Sample several solutions and let the answers vote.
- [The State of LLM Reasoning Model Inference](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling), Sebastian Raschka, 2025. A tour of inference-time methods beyond the book.
- [Rethinking Inference-Time Scaling: Efficiency Limits and Linguistic Signals](https://arxiv.org/abs/2504.14047), Junlin Wang et al., 2025. Compares voting and best-of-N without a verifier. The book cites it under its first title, "Think Deep, Think Fast".
- [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393), Niklas Muennighoff et al., 2025. A thousand carefully chosen examples, and a simple way to make a model think longer or shorter.

Also useful here: [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388), [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702).

## Chapter 5

**Watch**

- [Inference Scaling 2 (Logprob Scoring, Self-Refinement)](https://www.youtube.com/watch?v=TVMyOJ_3Gxo), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651), Aman Madaan et al., 2023. The loop of draft, feedback and revision.
- [DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning](https://arxiv.org/abs/2511.22570), Zhihong Shao et al., 2025. What refinement can reach when the model is trained to check itself.
- [What is the difference between likelihood and probability?](https://sebastianraschka.com/faq/docs/probability-vs-likelihood.html), Sebastian Raschka. Two words that chapter 5 needs you to keep apart.
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), Chuan Guo et al., 2017. Why a confident network is not automatically a right one.

Also useful here: [The State of LLM Reasoning Model Inference](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling), [Rethinking Inference-Time Scaling: Efficiency Limits and Linguistic Signals](https://arxiv.org/abs/2504.14047).

## Chapter 6

**Watch**

- [Reinforcement Learning 1 (Implementing GRPO for RLVR)](https://www.youtube.com/watch?v=237Hf7Q3lgg), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), Long Ouyang et al., 2022. The RLHF pipeline that verifiable rewards simplify.
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), Zhihong Shao et al., 2024. Introduced GRPO.
- [The State of Reinforcement Learning for LLM Reasoning](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training), Sebastian Raschka, 2025. From PPO to GRPO, with the equations next to each other.

**Download**

- [rasbt/math_full_minus_math500](https://github.com/rasbt/math_full_minus_math500), Sebastian Raschka, 2025. The 12,000 training problems: the MATH data without the 500 test problems. Apache-2.0.
- [rasbt/qwen3-from-scratch-grpo-checkpoints](https://huggingface.co/rasbt/qwen3-from-scratch-grpo-checkpoints), Sebastian Raschka, 2026. The models after GRPO, saved at many steps, 1.5 GB each. You can test them without any training. Apache-2.0.

Also useful here: [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms), [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948).

## Chapter 7

**Watch**

- [Reinforcement Learning 2 (Tracking, KL Terms, And More)](https://www.youtube.com/watch?v=VxfUrUrrczs), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), John Schulman et al., 2017. Where the clipped ratio comes from.
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476), Qiying Yu et al., 2025. Drops the KL term and skips groups without a signal, among other changes.
- [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783), Zichen Liu et al., 2025. Finds that normalizing per answer favors long wrong answers.
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071), Chujie Zheng et al., 2025. Policy ratios for whole answers, like in the book.
- [GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization](https://arxiv.org/abs/2601.05242), Shih-Yang Liu et al., 2026. What happens when several rewards are added before they are normalized.
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585), MiniMax, 2025. Introduces another way of clipping.
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556), DeepSeek-AI, 2025. GRPO changes used at scale.
- [GRPO++: Tricks for Making RL Actually Work](https://cameronrwolfe.substack.com/p/grpo-tricks), Cameron R. Wolfe, 2026. A long, careful comparison of GRPO variants.
- [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl), Feng Yao et al., 2025. Sampling and training with slightly different numbers is enough to derail a run.

Also useful here: [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), [The State of Reinforcement Learning for LLM Reasoning](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training), [rasbt/qwen3-from-scratch-grpo-checkpoints](https://huggingface.co/rasbt/qwen3-from-scratch-grpo-checkpoints).

## Chapter 8

**Watch**

- [Distillation](https://www.youtube.com/watch?v=msp69FR5NZs), Sebastian Raschka, 2026. The author codes this chapter live.

**Read**

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), Geoffrey Hinton et al., 2015. The classic form, where the student sees the teacher's probabilities.
- [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543), Yuxian Gu et al., 2023. Soft distillation for language models.
- [LIMO: Less is More for Reasoning](https://arxiv.org/abs/2502.03387), Yixin Ye et al., 2025. Argues that a small set of very good examples can be enough.
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649), Rishabh Agarwal et al., 2023. The student writes and the teacher corrects.
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947), Yoon Kim and Alexander M. Rush, 2016. Learning from the finished text of the teacher, long before reasoning models.
- [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines Lab, 2025. A middle way between chapters 6 and 8, with measurements.

**Download**

- [rasbt/math_distill](https://huggingface.co/datasets/rasbt/math_distill), Sebastian Raschka, 2026. The answers of DeepSeek-R1 and Qwen3 235B-A22B to the training problems and to MATH-500. Apache-2.0.
- [rasbt/qwen3-from-scratch-distill-checkpoints](https://huggingface.co/rasbt/qwen3-from-scratch-distill-checkpoints), Sebastian Raschka, 2026. The students of both teachers after each epoch, 1.5 GB each. Apache-2.0.

Also useful here: [Understanding Reasoning LLMs](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms), [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393).

## Appendix C

**Read**

- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), Jianlin Su et al., 2021. The original idea of rotating queries and keys.
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), Joshua Ainslie et al., 2023. Why several query heads can share one key-value head.
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), Biao Zhang, Rico Sennrich, 2019. Normalization without subtracting the mean.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), Noam Shazeer, 2020. Four pages behind the gated feedforward layer.
- [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens), nostalgebraist, 2020. Looks at what a model would say after every block.
- [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), Sebastian Raschka, 2025. How other model families differ from Qwen3.
- [Understanding and Coding Self-Attention, Multi-Head Attention, Causal-Attention, and Cross-Attention in LLMs](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention), Sebastian Raschka, 2024. Attention in small steps, with code. The last part is for paying readers.

**Use**

- [Qwen3 From Scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3), Sebastian Raschka. The author's notebooks with the same architecture in all sizes.

Also useful here: [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms), [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch), [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).

## Appendix D

**Use**

- [Safetensors](https://huggingface.co/docs/safetensors/index), Hugging Face. The file format of the official weights.
- [Memory-efficient Model Weight Loading](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/08_memory_efficient_weight_loading), Sebastian Raschka. From the author's earlier book: loading a model without holding the weights twice.
- [Command Line Interface (CLI)](https://huggingface.co/docs/huggingface_hub/guides/cli), Hugging Face. How to download model files with one command.

Also useful here: [Understanding and Implementing Qwen3 From Scratch](https://magazine.sebastianraschka.com/p/qwen3-from-scratch), [Qwen3: Think Deeper, Act Faster](https://qwen.ai/blog?id=qwen3), [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison), [Qwen3 From Scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3).

## Appendix E

**Read**

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), Woosuk Kwon et al., 2023. How servers pack many answers of unknown length into one GPU.
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu), Gyeong-In Yu et al., 2022. The paper that introduced batches with changing members.
- [Achieve 23x LLM Inference Throughput & Reduce p50 Latency](https://www.anyscale.com/blog/continuous-batching-llm-inference), Cade Daniel et al., 2023. A readable introduction to continuous batching, with measurements.

Also useful here: [Understanding and Coding Self-Attention, Multi-Head Attention, Causal-Attention, and Cross-Attention in LLMs](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention).

## Appendix F

**Read**

- [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300), Dan Hendrycks et al., 2020. The multiple-choice benchmark of appendix F.
- [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132), Wei-Lin Chiang et al., 2024. How votes of visitors become a ranking.
- [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879), Shivalika Singh et al., 2025. What can go wrong with such rankings.
- [A Survey on LLM-as-a-Judge](https://arxiv.org/abs/2411.15594), Jiawei Gu et al., 2024. Known biases of models that grade other models.
- [MM algorithms for generalized Bradley-Terry models](https://doi.org/10.1214/aos/1079120141), David R. Hunter, 2004. The method behind our ratings that ignore the order of votes.

**Download**

- [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), Center for AI Safety, 2022. The multiple-choice questions of appendix F, in 57 subjects. MIT.

Also useful here: [Understanding the 4 Main Approaches to LLM Evaluation (From Scratch)](https://magazine.sebastianraschka.com/p/llm-evaluation-4-approaches).

## Appendix G

**Use**

- [Chainlit](https://github.com/Chainlit/chainlit), Chainlit. The package that draws the chat window.

## Learning itself

The studies behind the way this project asks you to learn. [STUDY_SYSTEM.md](STUDY_SYSTEM.md) explains how we use them.

**Read**

- [Test-Enhanced Learning: Taking Memory Tests Improves Long-Term Retention](https://doi.org/10.1111/j.1467-9280.2006.01693.x), Henry L. Roediger, Jeffrey D. Karpicke, 2006. Recalling beats rereading after a week, though not after five minutes.
- [Distributed Practice in Verbal Recall Tasks: A Review and Quantitative Synthesis](https://doi.org/10.1037/0033-2909.132.3.354), Nicholas J. Cepeda et al., 2006. The evidence for spreading practice over time.
- [Spacing Effects in Learning: A Temporal Ridgeline of Optimal Retention](https://doi.org/10.1111/j.1467-9280.2008.02209.x), Nicholas J. Cepeda et al., 2008. The best gap between sessions grows with the time you want to remember.
- [The Shuffling of Mathematics Problems Improves Learning](https://doi.org/10.1007/s11251-007-9015-8), Doug Rohrer, Kelli Taylor, 2007. Mixed practice feels harder and works better for choosing a method.
- [The Generation Effect: Delineation of a Phenomenon](https://doi.org/10.1037/0278-7393.4.6.592), Norman J. Slamecka, Peter Graf, 1978. What you produce yourself, you remember better.
- [Unsuccessful Retrieval Attempts Enhance Subsequent Learning](https://doi.org/10.1037/a0015729), Nate Kornell et al., 2009. Why guessing first helps, even when the guess is wrong.
- [Eliciting Self-Explanations Improves Understanding](https://doi.org/10.1207/s15516709cog1803_3), Michelene T. H. Chi et al., 1994. Students who explained each line understood more.
- [Improving Students' Learning With Effective Learning Techniques](https://doi.org/10.1177/1529100612453266), John Dunlosky et al., 2013. A sober review of ten study techniques and their limits.
