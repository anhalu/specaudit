"""Shared pool and settings for certified golden suites. Frozen with the design note of 2026-12-22."""
import os
MODEL = os.environ.get("CERT_MODEL", "MODELS/Qwen3-0.6B")
SUITE_DIR = "DATA"
T = 64
EOS = [int(x) for x in os.environ.get("CERT_EOS", "151645,151643").split(",")]
TAUS = [0.25, 0.5, 1.0]
TAU = 0.5
COVER_R = 4
SUITE_MAX = 64
RESETS = [4, 8, 16, 24]
SETTINGS = {
    "none": {},
    "freq": {"frequency_penalty": 0.8},
    "pres": {"presence_penalty": 1.5},
    "rep_out": {"repetition_penalty": 1.3},   # SGLang: output tokens only
    "rep_all": {"repetition_penalty": 1.3},   # vLLM: prompt + output tokens
    "mint": {"min_tokens": 24},
    "bias": {"logit_bias": -100.0},
}
BIAS_TEXT = [" the", ",", ".", " and", " a", " of", " is", " to"]
TASKS = [
    "Write a short paragraph about {}.", "List five facts about {}.", "Explain {} to a child.",
    "What is {}? Answer in one short sentence.", "Is {} useful? Answer yes or no.",
    "Write a poem about {}.", "Give three questions a student may ask about {}.", "Write a title for an article on {}.",
    "Repeat the phrase '{}' ten times.", "Write a JSON object with four keys describing {}.",
    "Compare {} with a similar thing.", "Write a Python dictionary about {}.",
    "Name one thing related to {}. Reply with a single word.", "Write a dialogue between two people about {}.",
    "Give step by step instructions involving {}.", "Summarize the history of {} in two sentences.",
]
TOPICS = ("rivers,volcanoes,bicycles,coffee,bread,glass,paper,steel,cotton,salt,honey,whales,eagles,ants,horses,"
          "dolphins,tigers,oak trees,roses,wheat,rice,bananas,mountains,deserts,islands,glaciers,rain,lightning,"
          "the Moon,Mars,comets,telescopes,microscopes,batteries,magnets,lasers,radios,robots,compilers,databases,"
          "encryption,sorting algorithms,prime numbers,triangles,probability,chess,football,swimming,violins,"
          "pianos,paintings,photography,theatre,libraries,museums,trains,airplanes,submarines,bridges,elevators,"
          "clocks,maps,money,markets").split(",")


def pool():
    assert len(TOPICS) == 64 and len(TASKS) == 16
    return [t.format(x) for x in TOPICS for t in TASKS]


def applies(setting, engine):
    return setting != ("rep_all" if engine == "sglang" else "rep_out")
