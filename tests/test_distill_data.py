"""Teacher answers: where they come from, how they become tokens, and that no teacher is asked without consent."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from discerning_llms.config import GenerationConfig
from discerning_llms.distillation.data import (PUBLISHED, TeacherAnswer, build_example, load_generated, load_published,
                                               match_problems, target_text)
from discerning_llms.distillation.teachers import (ConsentError, ModelTeacher, ServerTeacher, generate_answers,
                                                   split_thinking)
from discerning_llms.evaluation.datasets import Problem, load

SUM = Problem("sums/7+5", "7+5=", "12")


def answer(thinking="7+5=12", content="\\boxed{12}", problem=SUM):
    return TeacherAnswer(problem, thinking, content, "me", "test")


def test_target_with_and_without_think_tags():
    assert target_text(answer()) == "<think>7+5=12</think>\n\n\\boxed{12}"
    assert target_text(answer(), think_tags=False) == "7+5=12\n\n\\boxed{12}"
    assert target_text(answer(thinking=""), think_tags=False) == "\\boxed{12}"
    assert target_text(answer(thinking="<think>a</think>")) == "<think>a</think>\n\n\\boxed{12}"        # no double tags
    with pytest.raises(ValueError, match="no final answer"):
        target_text(answer(content="  "))


def test_an_example_knows_where_the_answer_begins(toy_tokenizer):
    example = build_example(answer(), toy_tokenizer, prompt="plain")
    assert toy_tokenizer.decode(example.prompt_ids) == "7+5="
    assert toy_tokenizer.decode(example.answer_ids) == "<think>7+5=12</think>\n\n\\boxed{12}<|im_end|>"
    assert example.ids == example.prompt_ids + example.answer_ids


def test_rows_are_matched_to_problems_by_text():
    rows = [{"problem": "7+5=", "gtruth_answer": "12", "message_thinking": None, "message_content": "\\boxed{12}"}]
    found = match_problems(rows, [SUM], "R1", "file")
    assert found[0].problem is SUM and found[0].thinking == "" and (found[0].teacher, found[0].source) == ("R1", "file")
    with pytest.raises(ValueError, match="1 rows do not belong"):
        match_problems([{**rows[0], "problem": "something else"}], [SUM], "R1", "file")


def test_unknown_files_are_named():
    with pytest.raises(KeyError, match="teacher-r1-train"):
        load_published("teacher-gpt")
    assert all(dataset == ("math-train" if key.endswith("train") else "math500") for key, (_, dataset) in PUBLISHED.items())


def test_published_test_answers_belong_to_the_test_problems(real_files):
    real_files("teacher-r1-test"), real_files("math500")
    answers = load_published("teacher-r1-test")
    assert [a.problem for a in answers] == load("math500") and all(a.thinking for a in answers[:20])


@pytest.mark.parametrize("text, expected", [
    ("<think>a</think>\n\nb", ("a", "b")), ("a</think>b", ("a", "b")), ("just an answer", ("", "just an answer")),
    ("<think>never closed", ("", "<think>never closed")),
])
def test_splitting_a_response(text, expected):
    assert split_thinking(text) == expected


class Echo:
    name, source = "echo", "test"

    def __init__(self):
        self.asked = 0

    def answer(self, prompts):
        self.asked += len(prompts)
        return [("thought", f"\\boxed{{{len(p)}}}") for p in prompts]


def test_no_teacher_is_asked_without_consent(tmp_path):
    teacher = Echo()
    with pytest.raises(ConsentError, match="consent=True"):
        generate_answers([SUM], teacher, tmp_path / "a.jsonl")
    assert teacher.asked == 0 and not (tmp_path / "a.jsonl").exists()


def test_generation_resumes_and_loads_back(tmp_path):
    problems, teacher, path = load("toy")[:5], Echo(), tmp_path / "data" / "a.jsonl"
    generate_answers(problems[:3], teacher, path, consent=True, batch=2, say=lambda *_: None)
    generate_answers(problems, teacher, path, consent=True, batch=2, say=lambda *_: None)
    assert teacher.asked == 5
    loaded = load_generated(path, problems)
    assert [a.problem.id for a in loaded] == [p.id for p in problems] and loaded[0].source == "test"
    with pytest.raises(ValueError, match="unknown problem"):
        load_generated(path, problems[:2])


def test_a_loaded_model_can_be_the_teacher(tmp_path, toy_model, toy_tokenizer):
    teacher = ModelTeacher(toy_model, toy_tokenizer, "tiny", GenerationConfig(max_new_tokens=5))
    path = generate_answers(load("toy")[:3], teacher, tmp_path / "a.jsonl", consent=True, prompt="plain", say=lambda *_: None)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_a_remote_server_needs_permission_and_a_safe_connection():
    with pytest.raises(ConsentError, match="not this computer"):
        ServerTeacher("m", "https://example.com/v1/chat/completions")
    with pytest.raises(ValueError, match="https"):
        ServerTeacher("m", "http://example.com/v1", allow_remote=True)
    with pytest.raises(ValueError, match="web address"):
        ServerTeacher("m", "file:///etc/passwd")
    ServerTeacher("m", "https://example.com/v1/chat/completions", allow_remote=True)                  # creating sends nothing


def test_a_local_server_answers_and_the_key_stays_secret(tmp_path, monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.headers["Authorization"], body))
            if len(seen) == 2:
                self.send_error(500)
                return
            reply = {"choices": [{"message": {"content": "\\boxed{12}", "reasoning": "add the ones"}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        teacher = ServerTeacher("local-model", f"http://127.0.0.1:{server.server_port}/v1/chat/completions", key_variable="MY_KEY")
        with pytest.raises(ConsentError, match="MY_KEY"):
            teacher.answer(["x"])
        monkeypatch.setenv("MY_KEY", "very-secret")
        path = generate_answers([SUM], teacher, tmp_path / "a.jsonl", consent=True, say=lambda *_: None)
        assert seen[0][0] == "Bearer very-secret" and "7+5=" in seen[0][1]["messages"][0]["content"]
        row = json.loads(path.read_text(encoding="utf-8"))
        assert row["thinking"] == "add the ones" and "very-secret" not in json.dumps(row)
        with pytest.raises(RuntimeError, match="error 500") as failure:
            teacher.answer(["x"])
        assert "very-secret" not in str(failure.value)
    finally:
        server.shutdown()
