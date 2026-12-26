# Drills: rebuild it from memory

You understand an algorithm when you can write it on an empty page. Here are 14 functions, two for each chapter from 2 to 8. Every
file tells you what a function promises. You write the rest.

```bash
python study/drills/check.py                 # all drills: right, not right yet, not started
python study/drills/check.py top_p           # one drill
python study/drills/check.py top_p --hint    # a hint, then --hint 2 for the next one
```

The check calls your function with a few inputs. When a result is wrong, it compares it with typical mistakes. So it can tell you
"you drop the token that crosses the border" instead of "assertion failed".

| File | Functions | In the book |
| --- | --- | --- |
| [chapter_2.py](chapter_2.py) | `greedy`, `greedy_cached` | 2.6 to 2.8 |
| [chapter_3.py](chapter_3.py) | `last_box`, `wilson` | 3.4, 3.9 (the interval is our addition) |
| [chapter_4.py](chapter_4.py) | `top_p`, `majority` | 4.5, 4.6 |
| [chapter_5.py](chapter_5.py) | `answer_logprob`, `refine` | 5.6 to 5.8 |
| [chapter_6.py](chapter_6.py) | `advantages`, `policy_loss` | 6.7, 6.9 |
| [chapter_7.py](chapter_7.py) | `clipped_loss`, `format_reward` | 7.4, 7.6 |
| [chapter_8.py](chapter_8.py) | `distillation_loss`, `keep_short` | 8.4, 8.6 |

## How to work with them

1. Read the chapter and its notebook first. Wait a day.
2. Open the file and write the function **without looking anything up**. Ten minutes of struggle are part of the exercise.
3. Run the check. Read the message, fix the function, and use a hint only when you are stuck.
4. Explain each line to somebody, or write a comment that says why it is there.
5. Come back after two weeks. `git restore study/drills/chapter_4.py` empties the file again.

## Your functions train a model

```bash
python study/drills/train_with_yours.py
```

A tiny model knows one-digit sums, but it often forgets the carry. The script trains it with GRPO and uses **your** functions where
they are right, and ours where they are not. With ours, it goes from 53% to about 97% of the hidden sums in half a minute on a
laptop. This is a toy: it shows that the algorithm works, not how good a real model gets.

## For pytest

`python -m pytest study/drills` runs the same checks and skips what you have not started.
`DRILLS_REFERENCE=1 python -m pytest study/drills` tests the checks with the functions of the package.
