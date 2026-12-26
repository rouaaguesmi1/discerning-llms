# How to study with this project

Reading a chapter feels like understanding it. A week later, much of it is gone. This page describes a loop that works against that, a plan for twelve weeks, and what research says about each step.

## A chapter in five steps

| Step | What you do | Where | Time |
|---|---|---|---|
| 1. Read | Read the chapter in the book. After each section, close the book and say in one sentence what the section was for. | the book, and the author's [videos](RESOURCES.md) if you like | 2 to 3 minutes a page |
| 2. Answer | Go to "Check yourself" in the summary and answer the questions. Then open the answers, and read again only what you missed. | [summaries](summaries/README.md) | 20 minutes |
| 3. Predict and run | Write your guess into the cell before you run the next one. Then change something and guess again. | notebooks | 60 to 120 minutes |
| 4. Rebuild | A day later, write the central functions on an empty page. | [drills](../study/drills/README.md) | 30 to 40 minutes |
| 5. Come back | Answer the questions that are due today. They come from all chapters you have opened. | quiz, in the terminal or on the website | 10 to 15 minutes a day |

**An example with chapter 4.** You read section 4.5 on top-p sampling. In the notebook, you are asked how many tokens stay when the limit is 0.8. You guess, run the cell, and your guess is off by one, because the token that crosses the border stays too. The next day you write `top_p` from memory, and the check tells you if you made the same mistake again. Two days later the quiz asks about the token at the border. By now you know it, and the question moves to a box that comes back later.

## The quiz

```bash
python study/quiz.py                            # what is due today, and up to 10 new questions
python study/quiz.py --chapter 1 2 3            # only the chapters that you have read
python study/quiz.py --kind compare --cram      # practice without the calendar
python study/quiz.py --stats                    # boxes, and your weakest concepts
python study/search.py why does top-p keep one token more
```

There are five boxes. A new question counts as box 1. A right answer moves it up one box, a wrong answer sends it back to box 1.

| Box | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| The question comes back after | 1 day | 2 days | 4 days | 8 days | 16 days |

If you always answer a question right, you see it on day 0, 2, 6, 14 and 30, and then every 16 days. If you miss it once, it is back tomorrow. Weak questions come first, and questions of the same box are mixed over the chapters.

Your progress is stored outside the repository, so you can update the project without losing it. `--export` and `--import` carry it to another computer or to the website. If you prefer Anki, import [flashcards.csv](../study/flashcards.csv).

**Be strict with yourself.** Many questions ask for an explanation, and only you can say whether yours was right. "I would have known it" is a wrong answer.

## A plan for twelve weeks

It needs about five hours a week: one chapter, one drill and the daily quiz. The hours below count three minutes a page and the times from the notebooks. The two pauses are part of the plan. Use them, even when everything went well.

| Week | New | Comes back | Hours |
|---|---|---|---:|
| 1 | Set up the project. [Chapter 1](summaries/01-understanding-reasoning-models.md) with its notebook | | 3 |
| 2 | [Chapter 2](summaries/02-generating-text.md): the loop that writes text | Drill for chapter 2 | 5 |
| 3 | [Chapter 3](summaries/03-evaluating-reasoning-models.md): the verifier | Drill for chapter 3 | 5 |
| 4 | [Chapter 4](summaries/04-inference-time-scaling.md): prompts, sampling, votes | Drill for chapter 4 | 5 |
| 5 | **Pause.** [Appendix C](summaries/appendices.md): the inside of the model | Empty the drills of chapters 2 and 3 and write them again. Comparisons 1 to 4 below | 4 |
| 6 | [Chapter 5](summaries/05-self-refinement.md): scores and revisions | Drill for chapter 5 | 5 |
| 7 | [Chapter 6](summaries/06-reinforcement-learning.md): learning from rewards | Drill for chapter 6 | 6 |
| 8 | [Chapter 7](summaries/07-improving-grpo.md): longer and safer training | Drill for chapter 7, and the one for chapter 4 again | 6 |
| 9 | [Chapter 8](summaries/08-distillation.md): learning from a teacher | Drill for chapter 8 | 5 |
| 10 | **Pause.** Appendices D and E: larger models, many answers at once | Train the toy model with your own functions. Comparisons 5 to 9 | 5 |
| 11 | Appendices F and G: evaluation without a solution, a chat window | Drills for chapters 6 and 7 again | 5 |
| 12 | Your own experiment, see below | Only the quiz | 5 |

The quiz comes on top, with 10 to 15 minutes a day. We simulated somebody who follows this plan, answers 20 questions a day and gets 80% of them right. After twelve weeks, this person has met about 160 of the roughly 200 questions, and 130 of them are in the two highest boxes. With 30 questions a day, it is all of them. So do not worry when new questions have to wait. The weak ones come first, and that is intended.

**With less time**

| You have | Do this |
|---|---|
| One evening | [The pipeline on one page](REASONING_PIPELINE.md), then notebook 01 |
| Two weeks, and you want to measure and improve a finished model | Chapters 3, 4 and 5 with their notebooks and drills |
| Two weeks, and you want to train | Sections 3.4 to 3.8 for the grader, chapters 6 and 7, and [GRPO step by step](GRPO.md) |
| You know the book already | The quiz with `--cram`. Then read only the summaries of the chapters where you failed |

## Nine comparisons

These pairs are easy to mix up. Take one, and explain the difference aloud or in writing, without looking anything up. Give one example in which only one of the two changes. The quiz asks for the same pairs with `--kind compare`.

1. Reward and accuracy
2. Probability and log probability
3. The log probability of a token and of a whole answer
4. [Best-of-N](GLOSSARY.md#best-of-n) and [self-consistency](GLOSSARY.md#self-consistency)
5. More computation per question and more training
6. [RLHF](GLOSSARY.md#rlhf) and [RLVR](GLOSSARY.md#rlvr)
7. Reward and [advantage](GLOSSARY.md#advantage)
8. Policy loss and [KL penalty](GLOSSARY.md#kl-penalty)
9. Imitating a teacher and solving a new problem

## Your own experiment

1. **Ask** a question that a number can answer. "Does a vote of five help more on easy problems than on hard ones?"
2. **Predict** the number, and write down why you expect it.
3. **Change one thing** and keep the rest. The settings in [experiments/configs](../experiments/README.md) show what a run has to fix.
4. **Measure**, with the interval, and compare in pairs ([Evaluation](EVALUATION.md)).
5. **Write one page**: question, prediction, result, and what the result does not show ([Limitations](LIMITATIONS.md)).

If you have no GPU, do it with the toy model. It answers in seconds, and it surprises you just as often.

## Why these steps, and how sure is that?

| Step | What studies found | Where it ends |
|---|---|---|
| **Retrieve**: quiz, "Check yourself", self-tests | One week after learning, students who had tested themselves remembered more of a text than students who had read it again. After five minutes, it was the other way round [1]. A review of 222 classroom studies finds a medium gain (g = 0.50) [2]. | Reading again *feels* better: it raised the students' confidence [1]. So do not trust the feeling. |
| **Space**: five boxes | Reviews with pauses beat reviews in one block, and the best pause grows with the time you want to remember [3]. In a study with more than 1,350 people, it was 20 to 40% of one week, and 5 to 10% of one year [4]. | These studies used facts, not programming. Nobody has shown that 1, 2, 4, 8 and 16 days are the best numbers. They are easy to remember, and they grow. |
| **Interleave**: the quiz mixes chapters | 54 mathematics classes practiced either mixed or sorted tasks for four months. One month later, the mixed group solved 61% of a test, the other 38% [5]. | In a review of 59 studies, the gain for mathematics is small (g = 0.34), and for explanatory texts there is no clear one [6]. So read a chapter in one piece, and mix only the exercises. |
| **Generate and predict**: guess first, write from memory | People remember words that they produced better than words that they read [7]. A wrong guess surprises, and surprise seems to direct attention to the right answer [8]. | The first result is about single words. The author of the second calls the evidence initial. |
| **Explain**: "why" questions, comparisons | Learners who were asked to explain the material to themselves learned more: g = 0.55 over 64 reports [9]. | Your explanation can be wrong. Compare it with the summary afterwards. |
| **See it**: figures, interactive parts | In 24 studies on pictures of algorithms, it mattered more what students did with a picture than what it showed [10]. | Looking is not enough. Move a control with a question in mind. |
| **Break it**: bug zoo | Wrong solutions next to right ones helped learners who already knew the subject well. The others learned more from right solutions only [11]. | So the bug zoo comes late in each notebook. Skip it when the working version is not clear yet. |

A large review of ten ways to learn gives its best rating to only two of them, testing yourself and spreading the work over time. Explaining and mixing get a middle rating. Underlining and reading again get a low one [12].

**What we do not know.** Nobody has tested this project with learners. The studies above looked at other subjects, other people and mostly shorter times. The quiz measures how well you answer our questions, and that is not the same as being able to build something. Only your own experiment shows that.

**References.** We checked the details of each paper in Crossref and read its abstract.

1. H. L. Roediger, J. D. Karpicke (2006). Test-Enhanced Learning: Taking Memory Tests Improves Long-Term Retention. *Psychological Science* 17(3), 249–255. [doi](https://doi.org/10.1111/j.1467-9280.2006.01693.x)
2. C. Yang, L. Luo, M. A. Vadillo, R. Yu, D. R. Shanks (2021). Testing (quizzing) boosts classroom learning: A systematic and meta-analytic review. *Psychological Bulletin* 147(4), 399–435. [doi](https://doi.org/10.1037/bul0000309)
3. N. J. Cepeda, H. Pashler, E. Vul, J. T. Wixted, D. Rohrer (2006). Distributed practice in verbal recall tasks: A review and quantitative synthesis. *Psychological Bulletin* 132(3), 354–380. [doi](https://doi.org/10.1037/0033-2909.132.3.354)
4. N. J. Cepeda, E. Vul, D. Rohrer, J. T. Wixted, H. Pashler (2008). Spacing Effects in Learning: A Temporal Ridgeline of Optimal Retention. *Psychological Science* 19(11), 1095–1102. [doi](https://doi.org/10.1111/j.1467-9280.2008.02209.x)
5. D. Rohrer, R. F. Dedrick, M. K. Hartwig, C.-N. Cheung (2020). A randomized controlled trial of interleaved mathematics practice. *Journal of Educational Psychology* 112(1), 40–52. [doi](https://doi.org/10.1037/edu0000367)
6. M. Brunmair, T. Richter (2019). Similarity matters: A meta-analysis of interleaved learning and its moderators. *Psychological Bulletin* 145(11), 1029–1052. [doi](https://doi.org/10.1037/bul0000209)
7. N. J. Slamecka, P. Graf (1978). The generation effect: Delineation of a phenomenon. *Journal of Experimental Psychology: Human Learning and Memory* 4(6), 592–604. [doi](https://doi.org/10.1037/0278-7393.4.6.592)
8. G. Brod (2021). Predicting as a learning strategy. *Psychonomic Bulletin & Review* 28(6), 1839–1847. [doi](https://doi.org/10.3758/s13423-021-01904-1)
9. K. Bisra, Q. Liu, J. C. Nesbit, F. Salimi, P. H. Winne (2018). Inducing Self-Explanation: a Meta-Analysis. *Educational Psychology Review* 30(3), 703–725. [doi](https://doi.org/10.1007/s10648-018-9434-x)
10. C. D. Hundhausen, S. A. Douglas, J. T. Stasko (2002). A Meta-Study of Algorithm Visualization Effectiveness. *Journal of Visual Languages & Computing* 13(3), 259–290. [doi](https://doi.org/10.1006/jvlc.2002.0237)
11. C. S. Große, A. Renkl (2007). Finding and fixing errors in worked examples: Can this foster learning outcomes? *Learning and Instruction* 17(6), 612–634. [doi](https://doi.org/10.1016/j.learninstruc.2007.09.008)
12. J. Dunlosky, K. A. Rawson, E. J. Marsh, M. J. Nathan, D. T. Willingham (2013). Improving Students' Learning With Effective Learning Techniques: Promising Directions From Cognitive and Educational Psychology. *Psychological Science in the Public Interest* 14(1), 4–58. [doi](https://doi.org/10.1177/1529100612453266)
