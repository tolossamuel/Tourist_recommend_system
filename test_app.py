import pytest
from fastapi.testclient import TestClient

from app import app, recommender
from evaluate import load_queries, score
from places import COORDINATES, load_descriptions

client = TestClient(app)


def places(query):
    return [place for place, _ in client.get("/predict", params={"query": query}).json()]


def test_every_place_has_a_coordinates_entry_and_every_answer_key_names_a_place():
    known = set(load_descriptions())
    assert known == set(COORDINATES)
    for split in ("dev", "test"):
        for query, relevant in load_queries(split):
            assert relevant and relevant <= known, query


def test_coordinates_are_numbers_inside_ethiopia():
    for place, position in COORDINATES.items():
        if position:
            latitude, longitude = map(float, position)
            assert 3 < latitude < 15 and 32 < longitude < 48, place


def test_the_response_keeps_its_shape():
    body = client.get("/predict", params={"query": "see obelisks"}).json()
    assert body[0] == ["Axum", ["14.1239", "38.7245"]]
    assert len(body) <= 10


@pytest.mark.parametrize("query, place", [("volcanoe", "Danakil Depression"), ("OBELISK", "Axum")])
def test_typos_and_capitals_still_match(query, place):
    assert places(query)[0] == place


def test_a_query_that_matches_nothing_gives_an_empty_list():
    assert places("12345") == [] and places("") == []


def test_a_missing_or_very_long_query_is_refused():
    assert client.get("/predict").status_code == 422
    assert client.get("/predict", params={"query": "a" * 501}).status_code == 422


def test_quality_does_not_fall_on_the_dev_questions():
    result = score(lambda query: [place for place, _ in recommender.rank(query)], load_queries("dev"))
    assert result["hit@1"] >= 0.85 and result["hit@3"] >= 0.9
