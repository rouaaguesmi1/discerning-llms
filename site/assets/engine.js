/* The calculations behind the interactive parts of the website.

   Nothing here touches the page or the network. tests/test_site_engine.py runs this file with node and compares it with the
   Python code of the project, so the website and the notebooks cannot drift apart. */
"use strict";

const Engine = (() => {
  // --- chance and counting -------------------------------------------------------------------------------------------------------

  /** A stream of random numbers from 0 to 1 that is the same for the same seed. */
  function random(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state + 0x6D2B79F5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), state | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffled(items, next) {
    const list = [...items];
    for (let i = list.length - 1; i > 0; i--) {
      const j = Math.floor(next() * (i + 1));
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  }

  /** The 95% interval of a proportion (Wilson). */
  function wilson(correct, total, z = 1.959963984540054) {
    const share = correct / total, extra = z * z / total;
    const middle = (share + extra / 2) / (1 + extra);
    const half = z * Math.sqrt(share * (1 - share) / total + extra / (4 * total)) / (1 + extra);
    return [Math.max(0, middle - half), Math.min(1, middle + half)];
  }

  /** McNemar's exact test: the chance of a split at least this uneven if both methods were equally good. */
  function mcnemar(onlyFirst, onlySecond) {
    const total = onlyFirst + onlySecond;
    if (!total) return 1;
    let logTerm = -total * Math.LN2, tail = 0;
    for (let k = 0; k <= Math.min(onlyFirst, onlySecond); k++) {
      tail += Math.exp(logTerm);
      logTerm += Math.log((total - k) / (k + 1));
    }
    return Math.min(1, 2 * tail);
  }

  // --- choosing the next token ---------------------------------------------------------------------------------------------------

  /** Probabilities of the listed tokens at a temperature. `rest` holds groups of unlisted tokens: [their score, how many]. */
  function distribution(top, rest, temperature) {
    if (temperature === 0) return { listed: top.map((_, i) => (i === 0 ? 1 : 0)), other: 0 };
    const best = top[0][1], weight = (score) => Math.exp((score - best) / temperature);
    const listed = top.map(([, score]) => weight(score));
    const other = rest.reduce((sum, [score, count]) => sum + count * weight(score), 0);
    const total = listed.reduce((a, b) => a + b, other);
    return { listed: listed.map((w) => w / total), other: other / total };
  }

  /** Top-p as the book prints it: a token stays while the tokens before it hold less than the limit. The first one always stays. */
  function topP(listed, limit) {
    let before = 0;
    const kept = listed.map((p, i) => {
      const stays = i === 0 || before < limit;
      before += p;
      return stays;
    });
    const mass = listed.reduce((sum, p, i) => sum + (kept[i] ? p : 0), 0);
    return { kept, reachedByListed: before >= limit, probabilities: listed.map((p, i) => (kept[i] ? p / mass : 0)) };
  }

  function draw(probabilities, u) {
    let sum = 0;
    for (let i = 0; i < probabilities.length; i++) if ((sum += probabilities[i]) > u) return i;
    return probabilities.length;                              // one of the tokens that are not listed
  }

  // --- choosing one of several answers -------------------------------------------------------------------------------------------

  /** Majority vote. An empty answer has no vote. Of equally many votes, the answer that came first wins. */
  function vote(answers) {
    const counts = new Map();
    for (const answer of answers) if (answer) counts.set(answer, (counts.get(answer) || 0) + 1);
    if (!counts.size) return { index: -1, answer: null, counts, tied: [] };
    const most = Math.max(...counts.values()), tied = [...counts.keys()].filter((key) => counts.get(key) === most);
    return { index: answers.indexOf(tied[0]), answer: tied[0], counts, tied };
  }

  /** The place of the highest score. An empty answer never wins. */
  function best(scores, answers) {
    let chosen = -1;
    scores.forEach((score, i) => {
      if (answers[i] !== "" && (chosen < 0 || score > scores[chosen])) chosen = i;
    });
    return chosen;
  }

  // --- GRPO ----------------------------------------------------------------------------------------------------------------------

  const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

  /** (reward − mean) / (standard deviation + 0.0001). The standard deviation divides by n − 1. */
  function advantages(rewards) {
    const middle = mean(rewards);
    const deviation = Math.sqrt(rewards.reduce((sum, r) => sum + (r - middle) ** 2, 0) / (rewards.length - 1));
    return rewards.map((r) => (r - middle) / (deviation + 1e-4));
  }

  const policyLoss = (scores, logprobs) => -mean(scores.map((a, i) => a * logprobs[i]));

  /** The clipped objective of one answer, and whether it still pushes. */
  function clipped(ratio, advantage, epsilon) {
    const limited = Math.min(Math.max(ratio, 1 - epsilon), 1 + epsilon);
    const plain = ratio * advantage, bounded = limited * advantage;
    return { value: Math.min(plain, bounded), plain, pushes: advantage !== 0 && (plain < bounded || limited === ratio) };
  }

  const softmax = (scores) => {
    const top = Math.max(...scores), weights = scores.map((s) => Math.exp(s - top)), total = weights.reduce((a, b) => a + b, 0);
    return weights.map((w) => w / total);
  };
  const entropy = (p) => -p.reduce((sum, x) => sum + (x > 0 ? x * Math.log(x) : 0), 0);
  const divergence = (p, q) => p.reduce((sum, x, i) => sum + (x > 0 ? x * Math.log(x / q[i]) : 0), 0);

  /** Probabilities with which tokens are drawn, when the most likely come first in no particular order. */
  function sampling(p, temperature, limit) {
    const warm = softmax(p.map((x) => Math.log(x) / temperature));
    const order = warm.map((_, i) => i).sort((a, b) => warm[b] - warm[a]);
    const { probabilities } = topP(order.map((i) => warm[i]), limit), result = Array(p.length).fill(0);
    order.forEach((place, i) => { result[place] = probabilities[i]; });
    return result;
  }

  /** The average push of a KL term on every score. `book`: the sampled difference of log probabilities. `paper`: the estimate in the
      GRPO paper, u − log u − 1. `exact`: the sum over all tokens. */
  function klPush(term, p, start, drawn) {
    const logU = p.map((x, i) => Math.log(start[i] / x));
    const slopes = {                                          // derivative of the loss by the log probability of each token
      book: () => drawn,
      paper: () => drawn.map((c, i) => c * (1 - Math.exp(logU[i]))),
      exact: () => p.map((x, i) => x * (1 - logU[i])),
    }[term]();
    const total = slopes.reduce((a, b) => a + b, 0);
    return p.map((x, i) => -(slopes[i] - x * total));
  }

  // --- the verifier: extraction and the book's spelling --------------------------------------------------------------------------

  const NUMBER = /-?(?:\d+\/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;

  function boxes(text) {
    const found = [];
    for (let begin = text.indexOf("\\boxed"); begin >= 0; begin = text.indexOf("\\boxed", begin + 6)) {
      let position = begin + 6;
      while (position < text.length && /\s/.test(text[position])) position++;
      let content = null;
      if (text[position] === "{") {
        for (let depth = 0, end = position; end < text.length; end++) {
          depth += text[end] === "{" ? 1 : text[end] === "}" ? -1 : 0;
          if (depth === 0) { content = text.slice(position + 1, end); break; }
        }
      }
      found.push({ begin, content });
    }
    return found;
  }

  /** The last box; without one the last number; without a number the whole text. */
  function extract(text) {
    const found = boxes(text.trim()), last = found[found.length - 1];
    const facts = { boxes: found.filter((b) => b.content !== null).length, unclosed: Boolean(last) && last.content === null };
    if (last && last.content) return { answer: last.content.trim().replace(/^[$ ]+|[$ ]+$/g, ""), how: "box", ...facts };
    if (text) {
      const numbers = text.match(NUMBER);
      if (numbers) return { answer: numbers[numbers.length - 1], how: "last number", ...facts };
      return { answer: text, how: "full text", ...facts };
    }
    return { answer: "", how: "nothing", ...facts };
  }

  const PLAIN_SUPERSCRIPTS = Object.fromEntries([..."⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾"].map((c, i) => [c, "0123456789+-()"[i]]));
  const plainSuperscripts = (text) => [...text].map((c) => PLAIN_SUPERSCRIPTS[c] ?? c).join("");

  /* The rules follow normalize_text in reasoning_from_scratch/ch03.py, copyright (c) Sebastian Raschka, Apache License 2.0
     (licenses/reasoning-from-scratch-LICENSE.txt). Changes: written in JavaScript, and every step became a named rule. */
  const BOOK_RULES = [
    ["chat tokens", (t) => t.replace(/<\|[^>]+?\|>/g, "").trim()],
    ["choice label", (t) => t.replace(/^[A-Za-z]\s*[.:]\s*(.+)$/, "$1")],
    ["degrees", (t) => t.replace(/\^\s*\{\s*\\circ\s*\}/g, "").replace(/\^\s*\\circ/g, "").replace(/°/g, "")],
    ["text wrapper", (t) => t.replace(/^\\text\{(.+?)\}$/, "$1")],
    ["math delimiters", (t) => t.replace(/\\\(|\\\)|\\\[|\\\]/g, "")],
    ["sizes and spacing", (t) => t.replace(/\\left\s*/g, "").replace(/\\right\s*/g, "").replace(/\\,|\\!|\\;|\\:/g, "")],
    ["multiplication signs", (t) => t.replace(/\\cdot/g, "*").replace(/[·×]/g, "*")],
    ["one fraction command", (t) => t.replace(/\\\^\\circ/g, "").replace(/\\dfrac|\\tfrac/g, "\\frac")],
    ["superscript characters", (t) => plainSuperscripts(t.replace(/([0-9A-Za-z)\]}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)/g, "$1**$2"))],
    ["percent and dollar", (t) => t.replace(/\\%/g, "%").replace(/[$%]/g, "")],
    ["roots", (t) => t.replace(/\\sqrt\s*\{([^}]*)\}/g, "sqrt($1)").replace(/\\sqrt\s+([^\\\s{}]+)/g, "sqrt($1)")],
    ["fractions", (t) => t.replace(/\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, "($1)/($2)").replace(/\\frac\s+([^\s{}]+)\s+([^\s{}]+)/g, "($1)/($2)")],
    ["powers", (t) => t.replace(/\^/g, "**")],
    ["mixed numbers", (t) => t.replace(/(?<=\d)\s+(\d+\/\d+)/g, "+$1")],
    ["thousands separators", (t) => t.replace(/(?<=\d),(?=\d\d\d(\D|$))/g, "")],
    ["braces, spaces and case", (t) => t.replace(/[{}]/g, "").trim().toLowerCase()],
  ];
  const normalize = (text) => (text ? BOOK_RULES.reduce((t, [, apply]) => apply(t), text) : "");

  /** The rules that changed something, each with the text after it. */
  function steps(text) {
    const changed = [];
    for (const [name, apply] of text ? BOOK_RULES : []) {
      const after = apply(text);
      if (after !== text) changed.push({ name, after });
      text = after;
    }
    return changed;
  }

  // --- the verifier: value of an expression --------------------------------------------------------------------------------------

  class NotMath extends Error {}
  const C = (re, im = 0) => ({ re, im });
  const add = (a, b) => C(a.re + b.re, a.im + b.im), negate = (a) => C(-a.re, -a.im), minus = (a, b) => add(a, negate(b));
  const times = (a, b) => (a.im === 0 && b.im === 0 ? C(a.re * b.re) : C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re));
  const size = (a) => Math.hypot(a.re, a.im);
  function divide(a, b) {
    if (b.re === 0 && b.im === 0) throw new NotMath("division by zero");
    if (a.im === 0 && b.im === 0) return C(a.re / b.re);
    const d = b.re * b.re + b.im * b.im;
    return C((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
  }
  const logarithm = (a) => {
    if (size(a) === 0) throw new NotMath("logarithm of zero");
    return C(Math.log(size(a)), Math.atan2(a.im, a.re));
  };
  const exponential = (a) => C(Math.exp(a.re) * Math.cos(a.im), a.im === 0 ? 0 : Math.exp(a.re) * Math.sin(a.im));
  function power(a, b) {
    if (size(b) > 1e6) throw new NotMath("the exponent is too large");
    if (a.im === 0 && b.im === 0 && (a.re >= 0 || Number.isInteger(b.re))) {
      if (a.re === 0 && b.re < 0) throw new NotMath("division by zero");
      return C(a.re ** b.re);
    }
    if (size(a) === 0) return C(0);
    return exponential(times(b, logarithm(a)));
  }
  const real = (apply) => (a) => {
    const value = a.im === 0 ? apply(a.re) : NaN;
    if (Number.isNaN(value)) throw new NotMath("no real value");
    return C(value);
  };
  const FUNCTIONS = {
    sin: real(Math.sin), cos: real(Math.cos), tan: real(Math.tan), cot: real((x) => 1 / Math.tan(x)), sec: real((x) => 1 / Math.cos(x)),
    csc: real((x) => 1 / Math.sin(x)), arcsin: real(Math.asin), arccos: real(Math.acos), arctan: real(Math.atan), asin: real(Math.asin),
    acos: real(Math.acos), atan: real(Math.atan), sinh: real(Math.sinh), cosh: real(Math.cosh), tanh: real(Math.tanh), ln: logarithm,
    log: (a) => divide(logarithm(a), C(Math.LN10)), exp: exponential, abs: (a) => C(size(a)),
  };
  const GREEK = ("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi rho sigma tau phi varphi chi psi omega " +
    "Gamma Delta Theta Lambda Xi Sigma Phi Psi Omega").split(" ");
  const WORDS = new Set([...Object.keys(FUNCTIONS), "sqrt", "pi", "infty", "infinity", "oo"]);
  const TOKEN = new RegExp("\\s*(?:(?<number>(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+(?![A-Za-z\\d]))?)|\\\\(?<command>[A-Za-z]+|[%|{}])" +
    `|(?<word>(?:${[...WORDS].sort((a, b) => b.length - a.length).join("|")})(?![A-Za-z]))|(?<letter>[A-Za-z])` +
    "|(?<sign>\\*\\*|[-+*/^_(){}\\[\\]|!%,]))\\s*", "y");
  const ATOM_COMMANDS = new Set(["frac", "sqrt", "pi", "infty", "binom", "lfloor", "lceil", "lvert", ...GREEK, ...Object.keys(FUNCTIONS)]);
  const POINTS = 4;

  /** A fixed value for a variable: positive at points 0 and 1, negative at 2, and either at 3. */
  function letterValue(name, point) {
    let hash = 2166136261;
    for (const c of `${name}/${point}`) hash = Math.imul(hash ^ c.codePointAt(0), 16777619) >>> 0;
    const next = random(hash), value = next() * 3 + 0.5;
    return point === 2 || (point === 3 && next() < 0.5) ? -value : value;
  }

  function tokensOf(text) {
    const tokens = [];
    for (TOKEN.lastIndex = 0; TOKEN.lastIndex < text.length;) {
      const at = TOKEN.lastIndex, match = TOKEN.exec(text);
      if (!match) throw new NotMath(`unexpected "${text[at]}"`);
      const [kind, value] = Object.entries(match.groups).find(([, v]) => v !== undefined);
      tokens.push([kind, value]);
    }
    return tokens;
  }

  /** Recursive descent: sum, product, power, atom. Each step consumes tokens and returns a value. */
  class Parser {
    constructor(text, point) { this.tokens = tokensOf(text); this.at = 0; this.point = point; }
    get kind() { return this.at < this.tokens.length ? this.tokens[this.at][0] : null; }
    get text() { return this.at < this.tokens.length ? this.tokens[this.at][1] : ""; }
    take(...texts) {
      if (this.kind === null || this.kind === "number" || this.kind === "letter" || !texts.includes(this.text)) return false;
      this.at++;
      return true;
    }
    need(text) { if (!this.take(text)) throw new NotMath(`expected "${text}"`); }
    sum() {
      let value = this.product();
      while (this.kind === "sign" && (this.text === "+" || this.text === "-")) value = this.take("+") ? add(value, this.product()) : (this.take("-"), minus(value, this.product()));
      return value;
    }
    product() {
      let value = this.signed();
      for (;;) {
        if (this.take("*", "cdot", "times", "ast")) value = times(value, this.signed());
        else if (this.take("/", "div")) value = divide(value, this.signed());
        else if (this.startsAtom()) value = times(value, this.power());
        else return value;
      }
    }
    signed() { return this.take("-") ? negate(this.signed()) : this.take("+") ? this.signed() : this.power(); }
    startsAtom() {
      if (this.kind === "sign") return "({[".includes(this.text);
      return this.kind !== null && (this.kind !== "command" || ATOM_COMMANDS.has(this.text));
    }
    power() {
      let value = this.atom();
      while (this.kind === "sign" || this.kind === "command") {
        if (this.take("!")) {
          if (value.im !== 0 || !Number.isInteger(value.re) || value.re < 0 || value.re > 170) throw new NotMath("factorial");
          let product = 1;
          for (let k = 2; k <= value.re; k++) product *= k;
          value = C(product);
        } else if (this.take("%")) value = divide(value, C(100));
        else if (this.take("^", "**")) value = power(value, this.argument());
        else break;
      }
      return value;
    }
    argument() {
      if (this.take("{")) {
        const value = this.sum();
        this.need("}");
        return value;
      }
      if (this.take("-")) return negate(this.argument());
      const value = this.atom();
      return this.take("^", "**") ? power(value, this.argument()) : value;
    }
    shortArgument() {                                         // \frac43 is 4/3
      if (this.kind === "number" && this.text.length > 1 && /^\d+$/.test(this.text)) {
        const [digit, rest] = [this.text[0], this.text.slice(1)];
        this.tokens[this.at] = ["number", rest];
        return C(Number(digit));
      }
      return this.argument();
    }
    atom() {
      const { kind, text } = this;
      if (kind === null) throw new NotMath("the expression ends too early");
      this.at++;
      if (kind === "number") return this.mixed(C(Number(text)), text);
      if (kind === "letter") return this.name(text);
      if (kind === "word" || kind === "command") return this.command(text);
      for (const [opening, closing] of ["()", "{}", "[]", "||"]) {
        if (text === opening) {
          const value = this.sum();
          this.need(closing);
          return text === "|" ? C(size(value)) : value;
        }
      }
      throw new NotMath(`unexpected "${text}"`);
    }
    mixed(whole, text) {                                      // 1\frac{4}{5} is one and four fifths
      const following = this.tokens.slice(this.at, this.at + 7).map(([, t]) => t);
      if (/^\d+$/.test(text) && following[0] === "frac") {
        const digits = following.slice(1).filter((t) => t !== "{" && t !== "}").slice(0, 2);
        if (digits.length === 2 && digits.every((d) => /^\d+$/.test(d)) && Number(digits[0]) < Number(digits[1])) {
          this.at++;
          return add(whole, divide(this.shortArgument(), this.shortArgument()));
        }
      }
      return whole;
    }
    name(letter) {
      if (this.take("_")) {
        const begin = this.at;
        if (this.take("{")) {
          while (!this.take("}")) {
            if (this.kind === null) throw new NotMath("unclosed subscript");
            this.at++;
          }
        } else this.at++;
        letter += `_${this.tokens.slice(begin, this.at).map(([, t]) => t).filter((t) => t !== "{" && t !== "}").join("")}`;
      } else if (letter === "e") return C(Math.E);
      else if (letter === "i") return C(0, 1);
      return C(letterValue(letter, this.point));
    }
    command(text) {
      if (text === "frac") return divide(this.shortArgument(), this.shortArgument());
      if (text === "binom") {
        const n = this.shortArgument(), k = this.shortArgument();
        if (n.im || k.im || !Number.isInteger(k.re) || k.re < 0) throw new NotMath("binomial");
        let value = 1;
        for (let j = 1; j <= k.re; j++) value = value * (n.re - k.re + j) / j;
        return C(value);
      }
      if (text === "sqrt") {
        let root = C(2);
        if (this.take("[")) { root = this.sum(); this.need("]"); }
        const value = this.shortArgument();
        return value.im === 0 && value.re < 0 && root.re % 2 ? C(-((-value.re) ** (1 / root.re))) : power(value, divide(C(1), root));
      }
      if (text === "pi") return C(Math.PI);
      if (["infty", "infinity", "oo"].includes(text)) return C(Infinity);
      if (text === "lfloor" || text === "lceil") {
        const value = this.sum();
        this.need(`r${text.slice(1)}`);
        return C(text === "lfloor" ? Math.floor(value.re) : Math.ceil(value.re));
      }
      if (["lvert", "vert", "|"].includes(text)) {
        const value = this.sum();
        if (!this.take("rvert", "vert", "|")) throw new NotMath("unclosed absolute value");
        return C(size(value));
      }
      if (GREEK.includes(text)) return this.name(text);
      if (FUNCTIONS[text]) return this.function(text);
      throw new NotMath(`unknown command "${text}"`);
    }
    function(name) {
      let apply = FUNCTIONS[name], exponent = null;
      if (this.take("^", "**")) exponent = this.argument();
      if (name === "log" && this.take("_")) {
        const base = this.shortArgument();
        apply = (x) => divide(logarithm(x), logarithm(base));
      }
      const value = apply(["(", "{", "|"].includes(this.text) ? this.power() : this.simpleProduct());
      return exponent === null ? value : power(value, exponent);
    }
    simpleProduct() {                                         // \sin 2x means sin(2x)
      let value = this.signed();
      while (this.startsAtom() && !FUNCTIONS[this.text] && !["(", "{"].includes(this.text)) value = times(value, this.power());
      return value;
    }
  }

  function evaluate(text, point = 0) {
    if (text.length > 1000) throw new NotMath("the text is too long");
    const parser = new Parser(text, point), value = parser.sum();
    if (parser.kind !== null) throw new NotMath(`unexpected "${parser.text}"`);
    return value;
  }

  function sameNumber(a, b) {
    if (a.re === b.re && a.im === b.im) return true;
    const gap = size(minus(a, b)), large = Math.max(size(a), size(b));
    return Number.isFinite(large) && (gap <= large * 1e-11 || gap <= 1e-13);
  }

  function sameExpression(a, b) {
    if (/^-?\d+$/.test(a) && /^-?\d+$/.test(b)) return BigInt(a) === BigInt(b);        // long integers are compared digit by digit
    for (let point = 0; point < POINTS; point++) if (!sameNumber(evaluate(a, point), evaluate(b, point))) return false;
    return true;
  }

  // --- the verifier: what kind of answer is it? ----------------------------------------------------------------------------------

  const UNITS = new Set(`degree degrees radian radians unit units square cubic sq cu inch inches in foot feet ft yard yards mile miles mm cm km meter meters
    metre metres centimeter centimeters kilometer kilometers m kg g gram grams kilogram kilograms pound pounds lb lbs ounce ounces oz second seconds sec minute
    minutes min hour hours hr hrs day days week weeks month months year years cent cents dollar dollars per mph liter liters gallon gallons percent people
    students ways`.split(/\s+/));
  const WRAPPER = "\\\\(?:text|mbox|textbf|textit|textrm|mathrm|mathbf|mathit|operatorname|rm|bf)\\s*\\{([^{}]*)\\}";
  const EXPONENT = "(?:\\s*\\^\\s*(?:\\{\\s*\\d\\s*\\}|\\d))?";
  const RELATION = "=|<|>|\\\\(?:leq?|geq?|neq?|in|lt|gt)(?![A-Za-z])";
  const NAME = /^(?:[A-Za-z](?:_\{?\w+\}?)?(?:\s*\(\s*[A-Za-z]\s*\))?|\\[a-z]+)$/;
  const SIGNS = { "−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "⋅": "*", "÷": "/", "π": "\\pi ", "∞": "\\infty ", "√": "\\sqrt ", "≤": "\\le ", "≥": "\\ge ",
    "≠": "\\ne ", "∪": "\\cup ", "±": "\\pm ", "∈": "\\in ", "°": "", "θ": "\\theta ", "\u00a0": " " };
  const DROP = /\\\\|\\(?:left|right|[bB]igg?[lr]?|displaystyle|textstyle|limits|quad|qquad)(?![A-Za-z])|\\[,;:! ()[\]]|\$|~/g;
  const DEPTH = { "(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1 };

  function vulgar(character) {                                // ½ becomes \frac{1}{2}
    const parts = character.normalize("NFKD").split("⁄");
    return parts.length === 2 ? `\\frac{${parts[0]}}{${parts[1]}}` : character;
  }

  function repeating(_, whole, fixed, repeated) {             // 0.1\overline{6} becomes \frac{1}{6}
    const shift = 10n ** BigInt(fixed.length), nines = 10n ** BigInt(repeated.length) - 1n;
    let top = (BigInt(whole || 0) * shift + BigInt(fixed || 0)) * nines + BigInt(repeated), bottom = shift * nines;
    let [a, b] = [top, bottom];
    while (b) [a, b] = [b, a % b];
    return `\\frac{${top / a}}{${bottom / a}}`;
  }

  /** Remove formatting that never changes the meaning, and write special characters as LaTeX. */
  function tidy(text) {
    text = text.replace(/<\|[^>]+?\|>/g, "");
    text = [...text].map((c) => (c > "\u007f" ? SIGNS[c] ?? vulgar(c) : c)).join("");
    text = text.replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+/g, (m) => `^{${plainSuperscripts(m)}}`);
    text = text.replace(/(?<=\d)(?:,\\!\s*|\{,\}|\\,)(?=\d{3})/g, "").replace(/\\\$/g, "");
    text = text.replace(DROP, (m) => (m === "\\\\" ? m : " "));
    text = text.replace(/\^\s*(?:\{\s*\\circ\s*\}|\\circ)|\\(?:circ|degree)(?![A-Za-z])/g, "").replace(/\\[dtc]frac(?![A-Za-z])/g, "\\frac");
    text = text.replace(/(\d*)\.(\d*)\\overline\s*\{(\d+)\}/g, repeating);
    text = text.replace(/(?<![\d./^_{])(\d+)\s+(\d+)\s*\/\s*(\d+)(?![\d.])/g, "($1+$2/$3)");
    return text.replace(/\s+/g, " ").trim().replace(/[.,; ]+$/, "");
  }

  function split(text, separator) {                           // only outside of all brackets
    const pattern = new RegExp(separator, "y"), pieces = [];
    let depth = 0, begin = 0;
    for (let position = 0; position < text.length;) {
      pattern.lastIndex = position;
      const match = depth === 0 ? pattern.exec(text) : null;
      if (match && match[0]) {
        pieces.push(text.slice(begin, position));
        begin = position += match[0].length;
        continue;
      }
      depth += DEPTH[text[position]] || 0;
      position++;
    }
    return [...pieces, text.slice(begin)].map((piece) => piece.trim());
  }

  function withoutUnits(text) {
    text = text.replace(new RegExp(WRAPPER + EXPONENT, "g"), " ").trim();
    const match = text.match(new RegExp(`^(.*[\\d})\\]!%])\\s*([A-Za-z]+(?:[\\s./]+[A-Za-z]+)*)\\.?${EXPONENT}$`));
    return match && match[2].match(/[A-Za-z]+/g).every((word) => UNITS.has(word.toLowerCase())) ? match[1].trim() : text;
  }

  function outer(text) {
    for (const [opening, closing] of [["\\{", "\\}"], ["(", ")"], ["[", "]"], ["(", "]"], ["[", ")"]]) {
      if (text.startsWith(opening) && text.endsWith(closing) && text.length > opening.length + closing.length) {
        let depth = 0;
        for (let position = opening.length - 1; position < text.length - 1; position++) {
          depth += DEPTH[text[position]] || 0;
          if (depth === 0) return null;                       // the first bracket closes too early
        }
        return [opening[opening.length - 1] + closing[closing.length - 1], text.slice(opening.length, -closing.length).trim()];
      }
    }
    return null;
  }

  const form = (kind, parts = [], extra = "") => ({ kind, parts, extra });

  function members(parts) {
    return parts.flatMap((part) => (/\\(?:pm|mp)(?![A-Za-z])/.test(part)
      ? [["+", "-"], ["-", "+"]].map(([a, b]) => readForm(part.replace(/\\mp(?![A-Za-z])/g, b).replace(/\\pm(?![A-Za-z])/g, a)))
      : [readForm(part)]));
  }

  /** Recognize the kind of a tidy answer: number, words, tuple, set, union, matrix, relation or base. */
  function readForm(text) {
    text = text.replace(/\\text\s*\{\s*,?\s*(?:and|or)\s*\}|(?<=[\d})\]])\s*,?\s+(?:and|or)\s+/g, ", ").trim();
    let match = text.match(new RegExp(`^${WRAPPER}$`));
    if (match) return readForm(match[1].trim());
    if ((match = text.match(/^\\begin\{(\w*matrix|array)\}(?:\{[^}]*\})?(.*)\\end\{\1\}$/))) {
      const rows = match[2].split("\\\\").filter((row) => row.trim()).map((row) => split(row, "&"));
      return form("matrix", rows.flat().map(readForm), rows.map((row) => row.length).join(" "));
    }
    const signs = text.replace(/\{[^{}]*\}/g, "").match(new RegExp(RELATION, "g")) || [], sides = split(text, RELATION);
    if (sides.length > 1 && signs.length === sides.length - 1) {
      if (sides.length > 2 && signs.every((s) => s === "=")) return readForm(sides[sides.length - 1]);           // a = b = c: the result
      if (sides.length === 2) {
        const sign = signs[0].replace(/q$/, "").replace("\\lt", "<").replace("\\gt", ">"), [left, right] = sides.map(withoutUnits);
        const flipped = { ">": "<", "\\ge": "\\le" }[sign];
        return flipped ? form("relation", [right, left], flipped) : form("relation", [left, right], sign);
      }
    }
    let parts = split(text, "\\\\cup(?![A-Za-z])");
    if (parts.length > 1) return form("union", parts.map(readForm));
    text = withoutUnits(text) || [...text.matchAll(new RegExp(WRAPPER, "g"))].map((m) => m[1]).join(" ");
    if (/^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$/.test(text)) return form("number", [text.replace(/,/g, "")]);
    parts = split(text, ",").filter(Boolean);
    if (parts.length > 1) return form("set", members(parts));
    const wrapped = outer(text);
    if (wrapped) {
      parts = split(wrapped[1], ",");
      if (wrapped[0] === "{}") return form("set", members(parts));
      if (parts.length > 1) return form("tuple", parts.map(readForm), wrapped[0]);
    }
    if (/\\(?:pm|mp)(?![A-Za-z])/.test(text)) return form("set", members([text]));
    if ((match = text.match(/^(\d+)\s*_\s*\{?\s*(\d+)\s*\}?$/))) return form("base", [match[1]], match[2]);
    if ((match = text.match(/^\(?\s*([A-Za-z])\s*\)?$/))) return form("words", [match[1].toLowerCase()]);
    const words = text.match(/[A-Za-z]+/g) || [];
    if (/^[A-Za-z][A-Za-z'\- ]*$/.test(text) && words.some((w) => w.length > 1 && !WORDS.has(w.toLowerCase()))) return form("words", words.map((w) => w.toLowerCase()));
    return form("number", [text]);
  }

  function proportional(a, b, positive) {
    const ratios = [];
    for (let point = 0; point < POINTS; point++) {
      const [first, second] = [a, b].map(([left, right]) => minus(evaluate(left, point), evaluate(right, point)));
      const zero = [first, second].map((v) => size(v) < 1e-12);
      if (zero[0] !== zero[1]) return false;
      if (!zero[1]) ratios.push(divide(first, second));
    }
    return ratios.every((r) => sameNumber(r, ratios[0])) && !(positive && ratios.length && ratios[0].re < 0);
  }

  function compareForms(a, b) {
    const same = (x, y) => JSON.stringify([x.parts, x.extra]) === JSON.stringify([y.parts, y.extra]);
    if ((a.kind === "relation") !== (b.kind === "relation")) {
      const [relation, other] = a.kind === "relation" ? [a, b] : [b, a], [left, right] = relation.parts;
      if (["=", "\\in"].includes(relation.extra) && (!left || NAME.test(left) || readForm(left).kind === "words")) return compareForms(readForm(right), other);
    }
    if (a.kind !== b.kind) {
      if ([a.kind, b.kind].sort().join() === "base,number") return a.parts[0] === b.parts[0] ? [true, "same digits, base left out"] : [false, "different digits"];
      for (const [one, other] of [[a, b], [b, a]]) if (one.kind === "set" && one.parts.length === 1) return compareForms(one.parts[0], other);
      return [false, `different kinds: ${a.kind} and ${b.kind}`];
    }
    if (a.kind === "number") return compareNumbers(a.parts[0], b.parts[0]);
    if (a.kind === "words" || a.kind === "base") return same(a, b) ? [true, "same text"] : [false, "different text"];
    if (a.kind === "relation") return a.extra === b.extra && proportional(a.parts, b.parts, a.extra !== "=") ? [true, "same relation"] : [false, "different relation"];
    if (a.parts.length !== b.parts.length || (a.kind === "matrix" && a.extra !== b.extra)) return [false, "different number of parts"];
    if (a.kind === "tuple" && a.extra !== b.extra) return [false, `different brackets: ${a.extra} and ${b.extra}`];
    if (a.kind === "tuple" || a.kind === "matrix") {
      for (let i = 0; i < a.parts.length; i++) {
        const [equal, reason] = compareForms(a.parts[i], b.parts[i]);
        if (!equal) return [false, `part ${i + 1}: ${reason}`];
      }
      return [true, "same parts"];
    }
    const open = [...b.parts];                                // sets and unions: any order
    for (const one of a.parts) {
      const partner = open.findIndex((other) => compareForms(one, other)[0]);
      if (partner < 0) return [false, "a part has no partner"];
      open.splice(partner, 1);
    }
    return [true, "same parts"];
  }

  function compareNumbers(a, b) {
    if (sameExpression(a, b)) return [true, "same value"];
    if (a.endsWith("%") !== b.endsWith("%") && sameExpression(...[a, b].map((t) => t.replace(/[\\% ]+$/, "")))) return [true, "same value, percent sign left out"];
    return [false, "different value"];
  }

  /** Our own comparison: find out what kind of answer it is, then compare like with like. */
  function careful(prediction, reference) {
    const [a, b] = [tidy(prediction), tidy(reference)];
    if (a && a.replace(/ /g, "") === b.replace(/ /g, "")) return [true, "same text"];
    try {
      return compareForms(readForm(a), readForm(b));
    } catch (error) {
      if (error instanceof NotMath) return [false, `not an expression: ${error.message}`];
      throw error;
    }
  }

  /** The comparison of the book. Python asks SymPy whether the difference is zero. Here the same spelling is calculated at four points. */
  function book(prediction, reference) {
    const parts = (text) => {
      if (text.length >= 2 && "([".includes(text[0]) && ")]".includes(text[text.length - 1]) && text.slice(1, -1).includes(",")) {
        const found = text.slice(1, -1).split(",").map((part) => part.trim());
        if (found.every(Boolean)) return found;
      }
      return text ? [text] : [];
    };
    const [found, wanted] = [parts(normalize(prediction)), parts(normalize(reference))];
    if (!found.length || !wanted.length) return [false, "nothing to compare"];
    if (found.length !== wanted.length) return [false, "different number of parts"];
    let reason = "";
    for (let i = 0; i < wanted.length; i++) {
      let equal = found[i] === wanted[i];
      reason = "same text";
      if (!equal) [equal, reason] = sympyLike(found[i], wanted[i]);
      if (!equal) return [false, wanted.length > 1 ? `part ${i + 1}: ${reason}` : reason];
    }
    return [true, wanted.length > 1 ? "same parts" : reason];
  }

  function sympyLike(a, b) {
    const readable = (text) => {                              // what SymPy's reader accepts after the rules above
      if (/[^\w\s.+*/()!-]|_\D|\D_|\*\s*\*\s*\*|(?<!\*)\*\s+\*/.test(text)) throw new NotMath("SymPy cannot read this text");
      if (/(?<![\w.])0+\d/.test(text)) throw new NotMath("a number with a leading zero");
      return text.replace(/(\d)_(\d)/g, "$1$2")
        .replace(/(?<![a-z])[ei](?![a-z])/g, (letter, at) => (letter === "e" && /[\d.]$/.test(text.slice(0, at)) && /^e[+-]?\d/.test(text.slice(at)) ? letter : `${letter}_0`));
    };                                                        // e and i are ordinary letters, except in 1e3
    try {
      const [first, second] = [readable(a), readable(b)];
      const decimal = [first, second].some((t) => /\d\.|\.\d|\de/.test(t)) && ![first, second].some((t) => /[a-df-z]/.test(t));
      const equal = decimal ? evaluate(first).re === evaluate(second).re : sameExpression(first, second);        // SymPy adds 0.1 and 0.2 like a computer
      return equal ? [true, "same value"] : [false, "different value"];
    } catch (error) {
      if (error instanceof NotMath) return [false, `not comparable: ${error.message}`];
      throw error;
    }
  }

  /** Grade a whole answer in both ways. */
  function verify(response, reference) {
    const found = extract(response), nothing = [false, "no answer found"];
    return { ...found, steps: steps(found.answer), normalized: normalize(found.answer), referenceNormalized: normalize(reference),
      book: found.answer ? book(found.answer, reference) : nothing, careful: found.answer ? careful(found.answer, reference) : nothing };
  }

  // --- search (study/search.py) --------------------------------------------------------------------------------------------------

  const WORD = /[a-zα-ω0-9]+(?:[-_'][a-z0-9]+)*/g;

  function stem(word) {
    if (word.length <= 3 || !/^[a-zα-ω]+$/.test(word) || word === "bias") return word;
    if (word.endsWith("ies") && word.length > 4) word = `${word.slice(0, -3)}y`;
    else if (word.endsWith("es") && "sxz".includes(word[word.length - 3]) && word.length > 4) word = word.slice(0, -2);
    else if (word.endsWith("s") && !"sui".includes(word[word.length - 2])) word = word.slice(0, -1);
    for (const ending of ["ations", "ation", "ating", "ated", "ates", "ate", "ing", "ed"]) {
      let rest = word.slice(0, -ending.length);
      if (word.endsWith(ending) && rest.length >= 3 && /[aeiouy]/.test(rest)) {
        if (rest.length > 3 && rest[rest.length - 1] === rest[rest.length - 2] && !"aeiouls".includes(rest[rest.length - 1])) rest = rest.slice(0, -1);
        return rest.replace(/e+$/, "");
      }
    }
    return word.length > 4 ? word.replace(/e+$/, "") : word;
  }

  function wordsOf(text) {
    return (text.toLowerCase().match(WORD) || []).flatMap((word) => {
      const parts = word.split(/[-_']/);
      return parts.length > 1 ? [word, ...parts.filter((part) => part.length > 1)] : [word];
    });
  }

  function edits(a, b, limit) {
    let previous, before = [], row = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
      [previous, before, row] = [before, row, [i]];
      for (let j = 1; j <= b.length; j++) {
        let least = Math.min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
        if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) least = Math.min(least, previous[j - 2] + 1);
        row.push(least);
      }
      if (Math.min(...row) > limit) return limit + 1;
    }
    return row[row.length - 1];
  }

  /** BM25 over the concepts of site/kb.json. The index was counted by Python; here only the question is new. */
  class Search {
    constructor(kb) {
      this.concepts = kb.concepts;
      this.data = kb.search;
      this.stop = new Set(kb.search.stop);
      this.having = new Map();
      for (const count of kb.search.counts) for (const term of Object.keys(count)) this.having.set(term, (this.having.get(term) || 0) + 1);
    }
    terms(text) { return wordsOf(text).filter((w) => !this.stop.has(w) && (w.length > 1 || /\d/.test(w))).map(stem); }
    idf(term) {
      const n = this.having.get(term) || 0;
      return Math.log(1 + (this.concepts.length - n + 0.5) / (n + 0.5));
    }
    alias(term) { return Object.hasOwn(this.data.aliases, term) ? Object.keys(this.data.aliases[term]) : []; }
    isKnown(term) { return this.having.has(term) || Object.hasOwn(this.data.aliases, term); }
    /** Repair words that occur nowhere: the closest known word, one or two letters away. */
    repair(query) {
      const changes = [];
      for (const word of new Set(query.toLowerCase().match(WORD) || [])) {
        const terms = this.terms(word);
        if (this.stop.has(word) || !terms.length || terms.some((t) => this.isKnown(t)) || word.length < 4 || /^\d+$/.test(word)) continue;
        const allowed = word.length < 6 ? 1 : 2;
        let found = null;
        for (const [known, spellings] of Object.entries(this.data.spelling)) {
          for (const spelling of spellings) {
            if (Math.abs(spelling.length - word.length) > allowed) continue;
            const distance = edits(word, spelling, allowed), rank = [distance, -(this.having.get(known) || 0), spelling];
            if (distance <= allowed && (!found || rank[0] < found[0] || (rank[0] === found[0] && (rank[1] < found[1] || (rank[1] === found[1] && rank[2] < found[2]))))) found = rank;
          }
        }
        if (found) {
          changes.push([word, found[2]]);
          query = query.replace(new RegExp(`\\b${word}\\b`, "gi"), found[2]);
        }
      }
      return { query, changes };
    }
    search(query, top = 8) {
      const { k, b, bonus, aliasWeight, counts, lengths, average } = this.data;
      const own = new Set(this.terms(query)), wanted = new Map();
      if (!own.size) for (const word of wordsOf(query)) own.add(stem(word));
      for (const term of own) wanted.set(term, 1);
      for (const term of own) for (const ours of this.alias(term)) if (!wanted.has(ours)) wanted.set(ours, aliasWeight);
      const name = query.toLowerCase().split(/\s+/).filter(Boolean).join(" "), hits = [];
      this.concepts.forEach((concept, i) => {
        const parts = [];
        for (const [term, weight] of wanted) {
          const tf = Object.hasOwn(counts[i], term) ? counts[i][term] : 0;
          if (tf) parts.push({ term, points: weight * this.idf(term) * tf * (k + 1) / (tf + k * (1 - b + b * lengths[i] / average)) });
        }
        const extra = [concept.term, ...(concept.also || [])].some((n) => n.toLowerCase() === name) ? bonus : 0;
        if (parts.length || extra) hits.push({ concept, parts, bonus: extra, score: parts.reduce((sum, p) => sum + p.points, extra) });
      });
      return hits.sort((x, y) => y.score - x.score).slice(0, top);
    }
  }

  // --- quiz (study/quiz.py) ------------------------------------------------------------------------------------------------------

  const DAYS = { 1: 1, 2: 2, 3: 4, 4: 8, 5: 16 };
  const isoDay = (date) => `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
  function dayAfter(day, days) {
    const [y, m, d] = day.split("-").map(Number);
    return isoDay(new Date(y, m - 1, d + days, 12));
  }

  /** Right: one box up. Wrong: back to box 1. The box says after how many days the question returns. */
  function answered(record, right, today) {
    const old = record || { box: 1, due: today, asked: 0, right: 0, last: "" }, box = right ? Math.min(old.box + 1, 5) : 1;
    return { box, due: dayAfter(today, DAYS[box]), asked: old.asked + 1, right: old.right + (right ? 1 : 0), last: today };
  }

  /** The questions of a session: weak and overdue ones first, then new ones. */
  function choose(cards, records, today, { fresh = 10, limit = 20, cram = false } = {}) {
    const mixed = shuffled(cards, random(Number(today.replaceAll("-", ""))));
    if (cram) return mixed.map((card) => [records[card.id]?.box ?? 1, card]).sort((a, b) => a[0] - b[0]).map(([, card]) => card).slice(0, limit);
    const due = mixed.filter((card) => records[card.id] && records[card.id].due <= today);
    due.sort((a, b) => records[a.id].box - records[b.id].box || (records[a.id].due < records[b.id].due ? -1 : records[a.id].due > records[b.id].due ? 1 : 0));
    return [...due, ...mixed.filter((card) => !records[card.id]).slice(0, fresh)].slice(0, limit);
  }

  /** Take over records from another device. For each question the more recent answer counts. */
  function merged(mine, other) {
    const result = { ...mine };
    let taken = 0;
    for (const [id, record] of Object.entries(other)) {
      const own = result[id];
      if (!own || record.last > own.last || (record.last === own.last && record.asked > own.asked)) { result[id] = record; taken++; }
    }
    return { records: result, taken };
  }

  function validRecords(data) {
    if (data?.version !== 1 || typeof data.cards !== "object" || data.cards === null) return null;
    const fine = (r) => r && DAYS[r.box] && /^\d{4}-\d\d-\d\d$/.test(r.due) && Number.isInteger(r.asked) && Number.isInteger(r.right) && typeof r.last === "string";
    return Object.values(data.cards).every(fine) ? data.cards : null;
  }

  return { random, shuffled, wilson, mcnemar, distribution, topP, draw, vote, best, mean, advantages, policyLoss, clipped, softmax, entropy, divergence, sampling, klPush,
    boxes, extract, normalize, steps, tidy, evaluate, readForm, careful, book, verify, stem, wordsOf, edits, Search, DAYS, isoDay, dayAfter, answered, choose, merged, validRecords };
})();

if (typeof module !== "undefined") module.exports = Engine;
