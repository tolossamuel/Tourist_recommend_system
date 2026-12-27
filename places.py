"""The places the app can recommend: their descriptions (places.csv) and their coordinates."""

import csv
from pathlib import Path

DATA = Path(__file__).with_name("places.csv")

# Latitude and longitude as text, the way the API has always sent them. An empty list means unknown.
COORDINATES = {
    "Addis-Ababa": ["9.0192", "38.7525"],
    "Jimma": ["7.6753", "36.8373"],
    "Axum": ["14.1239", "38.7245"],
    "Awash National Park and Doho Hot Springs": ["9.13504", "40.08413"],
    "Gheralta": ["13.8256", "39.2831"],
    "Alalobed Hot Springs": [],
    "Arba Minch": ["6.03333", "37.55"],
    "Bahir Dar": ["11.59364", "37.39077"],
    "Chebera Churchura National Park": ["6.8872", "36.6363"],
    "Danakil Depression": ["11.8764", "41.9196"],
    "Dire Dawa": ["9.6049", "41.8585"],
    "Gambella National Park": ["8.0046", "34.0641"],
    "Gondar": ["12.6030", "37.4521"],
    "Hadar": ["11.1932", "40.5999"],
    "Harar": ["9.3124", "42.1218"],
    "Hawassa": ["7.0477", "38.4958"],
    "Jinka": ["5.7862", "36.5656"],
    "Kafa": ["7.3042", "36.0893"],
    "Lalibela": ["12.0309", "39.0476"],
    "Negash": ["13.8801", "39.5984"],
    "Simien Mountains": ["13.4928", "38.4436"],
    "Wonchi": ["8.666664", "37.916663"],
}


def load_descriptions(path=DATA):
    """Returns {place: [description, ...]}, in alphabetical order of place."""
    places = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            places.setdefault(row["city"].strip(), []).append(row["description"].strip())
    return dict(sorted(places.items()))
