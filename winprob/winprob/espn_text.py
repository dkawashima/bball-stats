"""ESPN's play wording, turned into the wording of the other sources."""
import re

FOUL_ON = re.compile(r"^(Technical )?Foul on (.+?)\.?$", re.I)
SUB = re.compile(r"^(.+?) subbing (in|out) for (.+)$")
MADE, MISSED = re.compile(r"\bmade "), re.compile(r"\bmissed ")
SKIP = ("Block Shot", "Dead Ball Rebound", "End Period", "End Game",
        "OfficialTVTimeOut")


def wording(kind: str, text: str) -> str:
    """The wording used by the other sources."""
    text = text.replace("\n", " ").strip()
    if m := FOUL_ON.match(text):
        return f"{m[1] or 'Personal '}foul committed by {m[2]}."
    if m := SUB.match(text):
        return f"Subbing {m[2]} for {m[3]}-{m[1]}"
    if "TimeOut" in kind:
        return f"{text} (timeout)"
    if kind == "Steal":
        return f"{text.removesuffix('.').removesuffix(' Steal')} steals"
    text = MADE.sub("makes ", MISSED.sub("misses ", text))  # some have no name
    return text.replace(" Free Throw", " free throw")
