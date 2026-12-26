"""Hard distillation: a small model learns from the written answers of a larger one (book chapter 8).

    teacher answers → filter → prompt and target tokens → cross-entropy on the target → a student
"""
