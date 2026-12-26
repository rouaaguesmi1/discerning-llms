"""One look for every figure: colors, typefaces, and the widths of letters.

There are two sets of colors with the same names, for light and dark surroundings. They were chosen by calculation: every pair
of the three data colors stays distinct with the common forms of color blindness, and every text color has a contrast of at
least 5:1. No chart uses more than three data colors. If there is more to compare, use small multiples.
"""
from __future__ import annotations

LIGHT = {
    "surface": "#f4f6f8", "raise": "#ffffff", "ink": "#17202a", "mute": "#55626f", "axis": "#8996a3", "line": "#d3dae1", "grid": "#e2e7eb",
    "acc": "#7a5600",                                                         # active things, and text that needs attention
    "s1": "#2d6fb7", "s2": "#b88100", "s3": "#8d2b66",                        # data: blue, brass, mulberry, always in this order
    "t1": "#e1ebf6", "t2": "#f7ecd2", "t3": "#f3e3ec", "t0": "#e8edf1",       # pale versions for areas behind text
    "right": "#1a7a3c", "wrong": "#b8342b", "t-right": "#dff1e4", "t-wrong": "#f9e2e0",      # verdicts, always with a sign
    "r0": "#e9f0f8", "r1": "#c5d9ee", "r2": "#96badf", "r3": "#5f95cd", "r4": "#2d6fb7", "r5": "#1b4d85",      # small to large
    "on-strong": "#ffffff",
}
DARK = {
    "surface": "#141b22", "raise": "#1c252e", "ink": "#e7ecf1", "mute": "#a3b1be", "axis": "#647382", "line": "#2f3b46", "grid": "#25303a",
    "acc": "#e5b649",
    "s1": "#5b9bd8", "s2": "#c08f1f", "s3": "#b5497f",
    "t1": "#1d3147", "t2": "#3a2e14", "t3": "#3c2132", "t0": "#26313b",
    "right": "#4fbf73", "wrong": "#ee7d74", "t-right": "#16331f", "t-wrong": "#421f1d",
    "r0": "#1b2836", "r1": "#203c59", "r2": "#2a557f", "r3": "#336798", "r4": "#5b9bd8", "r5": "#a5cdf2",
    "on-strong": "#0e1419",
}
SERIES = ("s1", "s2", "s3")
RAMP = ("r0", "r1", "r2", "r3", "r4", "r5")

# B612 was drawn for the instruments in Airbus cockpits. It is not required: letters are fitted to these widths in any font.
SANS = "B612,'Segoe UI',system-ui,sans-serif"
MONO = "'B612 Mono',ui-monospace,Consolas,monospace"
_WIDTHS = {
    0.2: "'|¦", 0.25: ",;·", 0.3: ".:Iij°²³¹ÌÍÎÏìíîïΙ⁴⁵⁶⁷⁸⁹⁻₀₁₂₃", 0.35: " !l¡ι‘’", 0.4: '"frtªº⁰', 0.45: "()-J[s",
    0.5: "=]cz¢§εζκξς“”↑↓≈≠", 0.525: "aç", 0.55: "$*/?FLS\\_`ekvxy£¨©®¯´¸¿àáâãäåèéêë÷ýÿΓγλτ–−✓",
    0.6: "+CEKPTYZbdghnopqu}¤¥±ÈÉÊËÝñòóôõöøùúûüþΕΖΚΞΡΣΤΥβδηθμνου•", 0.65: "{0123456789<>ABDGRVXµÀÁÂÃÄÅÇÐÞßðΑΒΛΧπσχ≤≥",
    0.7: "&HU«¶»ÙÚÛÜΗΦΨα", 0.75: "N^w~¼½¾ÑΔΝφψ…←→", 0.8: "OQÒÓÔÕÖ×ØΘΟΩω√", 0.85: "#¬Ææ∞", 0.9: "%MmΜ", 0.95: "W", 1.0: "@", 1.05: "—"}
WIDTHS = {letter: width for width, letters in _WIDTHS.items() for letter in letters}
MONO_WIDTH = 0.65


def text_width(words: str, size: float, mono: bool = False) -> float:
    """Width in pixels. Bold letters are as wide as regular ones in this typeface."""
    return size * (MONO_WIDTH * len(words) if mono else sum(WIDTHS.get(letter, 0.65) for letter in words))


def css(names: set[str] | None = None) -> str:
    """Style rules for the color names in use. Readers who prefer dark pages get the dark set."""
    def rules(colors: dict[str, str]) -> str:
        return "".join(f".{kind}-{name}{{{prop}:{value}}}" for name, value in colors.items()
                       for kind, prop in (("fi", "fill"), ("st", "stroke")) if names is None or f"{kind}-{name}" in names)
    return (f".dl{{font-family:{SANS}}}.dl .mono{{font-family:{MONO}}}.dl .bold{{font-weight:700}}.dl .none{{fill:none}}"
            f"{rules(LIGHT)}@media(prefers-color-scheme:dark){{{rules(DARK)}}}")
