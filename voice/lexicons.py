"""Closed word lists used by feature extraction.

The function-word list is fixed (not POS-dependent) so that short candidate texts and long corpora
are measured identically. It covers English closed-class words plus common discourse adverbs.
"""

FUNCTION_WORDS = frozenset(
    """
a about above across after afterwards again against all almost alone along already also although
always am among amongst an and another any anybody anyhow anyone anything anyway anyways anywhere
are around as at be because been before beforehand behind being below beside besides between beyond
both but by can cannot could did do does doing done down during each either else elsewhere enough
especially even ever every everybody everyone everything everywhere except few for former formerly
from further furthermore had has have having he hence her here hereby herein hers herself him himself
his how however i if in indeed instead into is it its itself just least less lest like likely many
may maybe me meanwhile might mine more moreover most mostly much must my myself namely neither never
nevertheless next no nobody none nonetheless noone nor not nothing now nowhere of off often on once
one ones only onto or other others otherwise ought our ours ourselves out over own perhaps quite
rather really same several shall she should since so some somebody somehow someone something
sometime sometimes somewhat somewhere still such than that the their theirs them themselves then
thence there thereafter thereby therefore therein thereupon these they this those though through
throughout thus till to together too toward towards under unless until up upon us very via was we
well were what whatever when whence whenever where whereas whereby wherein whereupon wherever whether
which while whither who whoever whole whom whose why will with within without would yet you your
yours yourself yourselves actually basically certainly clearly frankly honestly obviously probably
simply surely truly arguably admittedly ultimately essentially generally usually typically
n't 're 've 'll 'd 'm 's
""".split()
)

# Pronouns of the first person, for structure statistics.
FIRST_PERSON = frozenset("i me my mine myself we us our ours ourselves".split())

# US/UK spelling pairs (US first).
SPELLING_PAIRS = [
    ("color", "colour"), ("favor", "favour"), ("favorite", "favourite"), ("honor", "honour"),
    ("humor", "humour"), ("labor", "labour"), ("neighbor", "neighbour"), ("behavior", "behaviour"),
    ("center", "centre"), ("theater", "theatre"), ("meter", "metre"), ("fiber", "fibre"),
    ("organize", "organise"), ("organization", "organisation"), ("realize", "realise"),
    ("recognize", "recognise"), ("analyze", "analyse"), ("apologize", "apologise"),
    ("criticize", "criticise"), ("emphasize", "emphasise"), ("prioritize", "prioritise"),
    ("defense", "defence"), ("offense", "offence"), ("license", "licence"), ("practice", "practise"),
    ("traveled", "travelled"), ("traveling", "travelling"), ("canceled", "cancelled"),
    ("modeling", "modelling"), ("labeled", "labelled"), ("gray", "grey"), ("program", "programme"),
    ("catalog", "catalogue"), ("dialog", "dialogue"), ("judgment", "judgement"), ("aging", "ageing"),
    ("skeptical", "sceptical"), ("mold", "mould"), ("plow", "plough"), ("cozy", "cosy"),
]
US_WORDS = {us for us, _ in SPELLING_PAIRS}
UK_WORDS = {uk for _, uk in SPELLING_PAIRS}

CONTRACTION_TOKENS = frozenset("n't 're 've 'll 'd 'm".split())

# Punctuation marks counted per 1k tokens. Keys are display names.
PUNCT_PATTERNS = {
    "comma": r",",
    "semicolon": r";",
    "colon": r":",
    "em_dash": r"—|(?<!-)--(?!-)",
    "en_dash": r"–",
    "spaced_hyphen": r"(?<=\s)-(?=\s)",
    "paren": r"\(",
    "exclamation": r"!",
    "question": r"\?",
    "ellipsis": r"…|\.\.\.",
    "double_quote": r"[“\"]",
    "single_quote_pair": r"‘",
}
