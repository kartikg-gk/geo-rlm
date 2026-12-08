"""Prompts the model sees, shared by the eval drivers and the training taskset."""

RULES = (
    "You are standing somewhere on Earth inside a street-level panorama. Work out where and "
    "submit guess(lat, lon). Score falls with distance (about half at 1,000 km). You have 12 "
    "env actions: look (0.01), zoom (0.01), pin (0.02), move (0.05); their total cost (capped at "
    "0.2) scales your score down. guess is free, ends the round, and still works after the 12 "
    "actions are spent. A round without a guess, or with an invalid one, scores 0. Headings are compass degrees "
    "(0 north, 90 east). pin names the country and nearest town at a coordinate and never says "
    "how close it is to the answer. The opening view is attached."
)

RLM_PROMPT = (
    RULES + " Use the geo_rlm_skill module in your Python kernel (import geo_rlm_skill as geo); "
    "its functions are async. New views are shown to you automatically; geo.read(view) gives "
    "your code the image (free); geo.attach(image) shows any image again, geo.place(lat, lon) names "
    "the country and nearest town without pinning, geo.map(lat, lon) shows a border map with your "
    "pins (attach, place and map share 24 free uses, then 0.01 each). You have at most 15 model turns; few is better. A good round: one cell that looks "
    "in all four directions in a loop (views = [await geo.look(h) for h in (0, 90, 180, 270)]), study "
    "them, zoom or pin only if a clue needs it, then guess; guess ends your turn. Keep text short."
)

TOOLCALL_PROMPT = RULES + " Call one tool at a time."
