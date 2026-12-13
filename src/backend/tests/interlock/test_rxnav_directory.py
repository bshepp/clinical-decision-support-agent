"""RxNavDirectory against a mocked RxNav: no real network, no sleeping."""
import json

import httpx
import pytest

from app.interlock.sources import ClassRef, SourceUnavailable
from app.sources.rxnav import NLM_ATTRIBUTION, RxNavDirectory


def _json(body, status=200):
    return httpx.Response(status, content=json.dumps(body).encode("utf-8"),
                          headers={"content-type": "application/json"})


def _related(pairs):
    return {"relatedGroup": {"conceptGroup": [{"tty": "IN", "conceptProperties": [
        {"rxcui": k, "name": n} for k, n in pairs]}]}}


def _classes(pairs):
    return {"rxclassDrugInfoList": {"rxclassDrugInfo": [
        {"rxclassMinConceptItem": {"classId": i, "className": n}} for i, n in pairs]}}


class Handler:
    """Matches a route on a substring of the URL; records every requested URL."""

    def __init__(self, routes):
        self.routes = routes
        self.seen = []

    def __call__(self, request):
        url = str(request.url)
        self.seen.append(url)
        for fragment, answer in self.routes.items():
            if fragment in url:
                if isinstance(answer, Exception):
                    raise answer
                return httpx.Response(answer.status_code, content=answer.content,
                                      headers=answer.headers)
        raise AssertionError(f"unrouted request {url}")


def _directory_and_handler(tmp_path, routes, **kwargs):
    handler = Handler(routes)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    kwargs.setdefault("min_interval", 0)
    return RxNavDirectory(tmp_path, client=client, base_url="https://rx.test/REST",
                          **kwargs), handler


def _directory(tmp_path, routes, **kwargs):
    return _directory_and_handler(tmp_path, routes, **kwargs)[0]


WARFARIN = {"rxcui.json": _json({"idGroup": {"rxnormId": ["11289"]}}),
            "related.json": _json(_related([("11289", "warfarin")]))}


async def test_brand_resolves_through_related_ingredients(tmp_path):
    d, h = _directory_and_handler(tmp_path, {
        "rxcui.json": _json({"idGroup": {"rxnormId": ["202421"]}}),
        "related.json": _json(_related([("11289", "warfarin")]))})
    r = await d.resolve("Coumadin")
    assert (r.keys, r.names) == (("11289",), ("warfarin",))
    rxcui_urls = [u for u in h.seen if "rxcui.json" in u]
    assert rxcui_urls and all("search=2" in u for u in rxcui_urls)
    assert any("/rxcui/202421/related.json" in u and "tty=IN" in u for u in h.seen)


async def test_combination_brand_gives_every_ingredient_sorted(tmp_path):
    d = _directory(tmp_path, {
        "rxcui.json": _json({"idGroup": {"rxnormId": ["1"]}}),
        "related.json": _json(_related([("10829", "trimethoprim"),
                                        ("10180", "sulfamethoxazole")]))})
    r = await d.resolve("Bactrim")
    assert r.keys == ("10180", "10829")
    assert r.names == ("sulfamethoxazole", "trimethoprim")


async def test_unrecognised_name_is_none_and_is_cached(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"rxcui.json": _json({"idGroup": {}})})
    assert await d.resolve("metropolol") is None
    assert await d.resolve("metropolol") is None
    assert len(h.seen) == 1


async def test_no_listed_ingredients_is_none_not_an_empty_drug(tmp_path):
    d = _directory(tmp_path, {
        "rxcui.json": _json({"idGroup": {"rxnormId": ["5"]}}),
        "related.json": _json({"relatedGroup": {"rxcui": "5"}})})
    assert await d.resolve("odd") is None


@pytest.mark.parametrize("fault", [
    httpx.ConnectError("x"), httpx.ReadTimeout("x"),
    httpx.Response(404), httpx.Response(429), httpx.Response(500),
    httpx.Response(200, text="<html>"), _json({"unexpected": 1}), _json([1, 2]),
    _json({"idGroup": {"rxnormId": ["../etc"]}}),
])
async def test_every_fault_is_unavailable_and_is_never_cached(tmp_path, fault):
    d, h = _directory_and_handler(tmp_path, {"rxcui.json": fault})
    with pytest.raises(SourceUnavailable):
        await d.resolve("warfarin")
    assert list(tmp_path.glob("*.json")) == []
    h.routes = dict(WARFARIN)
    assert (await d.resolve("warfarin")).keys == ("11289",)


@pytest.mark.parametrize("fault", [
    httpx.ReadTimeout("x"), httpx.Response(500), _json({"unexpected": 1}),
    _json({"relatedGroup": {"conceptGroup": [{"conceptProperties": [{"name": "x"}]}]}}),
    _json({"relatedGroup": {"conceptGroup": [{"conceptProperties": [
        {"rxcui": "abc", "name": "x"}]}]}}),
])
async def test_related_fault_is_unavailable_and_not_cached(tmp_path, fault):
    d, h = _directory_and_handler(tmp_path, {
        "rxcui.json": _json({"idGroup": {"rxnormId": ["202421"]}}), "related.json": fault})
    with pytest.raises(SourceUnavailable):
        await d.resolve("Coumadin")
    h.routes["related.json"] = _json(_related([("11289", "warfarin")]))
    assert (await d.resolve("Coumadin")).keys == ("11289",)


async def test_non_digit_concept_id_never_reaches_a_path(tmp_path):
    d, h = _directory_and_handler(tmp_path, {
        "rxcui.json": _json({"idGroup": {"rxnormId": ["12/../../x"]}})})
    with pytest.raises(SourceUnavailable):
        await d.resolve("warfarin")
    assert not any("related.json" in u for u in h.seen)


async def test_never_uses_approximate_matching(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"rxcui.json": _json({"idGroup": {}})})
    await d.resolve("metropolol")
    assert h.seen and not any("approximateTerm" in u for u in h.seen)


async def test_drug_name_is_sent_as_an_encoded_parameter(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"rxcui.json": _json({"idGroup": {}})})
    await d.resolve("a&b/../c d")
    assert "name=a%26b%2F..%2Fc+d" in h.seen[0] or "name=a%26b%2F..%2Fc%20d" in h.seen[0]


async def test_cache_file_names_are_hashes(tmp_path):
    d = _directory(tmp_path, {"rxcui.json": _json({"idGroup": {}})})
    await d.resolve("warfarin ../x")
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    stem = files[0].stem
    assert len(stem) == 64 and set(stem) <= set("0123456789abcdef")


MEDRT = "relaSource=MEDRT"
DAILYMED = "relaSource=DAILYMED"


async def test_drug_classes_merges_both_relations(tmp_path):
    d, h = _directory_and_handler(tmp_path, {
        MEDRT: _json(_classes([("D010406", "Penicillins")])),
        DAILYMED: _json(_classes([("D010406", "Penicillins"),
                                  ("N0000175503", "Amide")]))})
    got = await d.drug_classes("723")
    assert got == [ClassRef(id="D010406", name="Penicillins"),
                   ClassRef(id="N0000175503", name="Amide")]
    assert any("relas=ci_chemclass" in u for u in h.seen)
    assert any("relas=has_chemical_structure" in u for u in h.seen)


async def test_drug_classes_single_shared_class_is_one_ref(tmp_path):
    d = _directory(tmp_path, {MEDRT: _json(_classes([("D010406", "Penicillins")])),
                              DAILYMED: _json(_classes([("D010406", "Penicillins")]))})
    assert await d.drug_classes("723") == [ClassRef(id="D010406", name="Penicillins")]


async def test_drug_classes_none_means_both_relations_list_nothing_and_is_cached(tmp_path):
    d, h = _directory_and_handler(tmp_path, {MEDRT: _json({}), DAILYMED: _json({})})
    assert await d.drug_classes("723") is None
    assert await d.drug_classes("723") is None
    assert len(h.seen) == 2


async def test_drug_classes_one_empty_one_listed_is_the_listed(tmp_path):
    d = _directory(tmp_path, {MEDRT: _json({}),
                              DAILYMED: _json(_classes([("D010406", "Penicillins")]))})
    assert await d.drug_classes("723") == [ClassRef(id="D010406", name="Penicillins")]


@pytest.mark.parametrize("fault", [
    httpx.ReadTimeout("x"), httpx.Response(500), httpx.Response(200, text="nope"),
    _json({"unexpected": 1})])
@pytest.mark.parametrize("failing", [MEDRT, DAILYMED])
async def test_drug_classes_failure_of_either_relation_is_unavailable(tmp_path, fault, failing):
    other = DAILYMED if failing == MEDRT else MEDRT
    d, h = _directory_and_handler(tmp_path, {failing: fault, other: _json({})})
    with pytest.raises(SourceUnavailable):
        await d.drug_classes("723")
    h.routes = {MEDRT: _json({}), DAILYMED: _json(_classes([("D1", "X")]))}
    assert await d.drug_classes("723") == [ClassRef(id="D1", name="X")]


async def test_drug_classes_rejects_non_digit_key(tmp_path):
    d, h = _directory_and_handler(tmp_path, {})
    with pytest.raises(SourceUnavailable):
        await d.drug_classes("../x")
    assert h.seen == []


async def test_resolve_class_keeps_only_chem_classes(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"byName.json": _json({
        "rxclassMinConceptList": {"rxclassMinConcept": [
            {"classId": "D010406", "className": "Penicillins", "classType": "CHEM"},
            {"classId": "N1", "className": "Penicillin Antibacterial", "classType": "EPC"}]}})})
    assert await d.resolve_class("penicillins") == [ClassRef(id="D010406", name="Penicillins")]
    assert "className=penicillins" in h.seen[0]


async def test_resolve_class_nothing_listed_is_empty_and_cached(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"byName.json": _json({})})
    assert await d.resolve_class("zzz") == []
    assert await d.resolve_class("zzz") == []
    assert len(h.seen) == 1


async def test_resolve_class_failure_is_unavailable_not_empty(tmp_path):
    d = _directory(tmp_path, {"byName.json": httpx.Response(500)})
    with pytest.raises(SourceUnavailable):
        await d.resolve_class("penicillins")
    assert list(tmp_path.glob("*.json")) == []


async def test_atc_letters(tmp_path):
    d, h = _directory_and_handler(tmp_path, {"byDrugName.json": _json(
        _classes([("B01AA03", "Warfarin"), ("C10AA", "x"), ("B01", "y")]))})
    assert await d.atc_letters("warfarin") == {"B", "C"}
    assert "relaSource=ATC" in h.seen[0]


async def test_atc_letters_failure_is_unavailable(tmp_path):
    d = _directory(tmp_path, {"byDrugName.json": httpx.Response(503)})
    with pytest.raises(SourceUnavailable):
        await d.atc_letters("warfarin")


async def test_fetch_version_and_names(tmp_path):
    d, h = _directory_and_handler(tmp_path, {
        "version.json": _json({"version": "02-Nov-2026"}),
        "allconcepts.json": _json({"minConceptGroup": {"minConcept": [
            {"rxcui": "1", "name": "warfarin", "tty": "IN"},
            {"rxcui": "2", "name": "Coumadin", "tty": "BN"}]}})})
    assert await d.fetch_version() == "02-Nov-2026"
    assert await d.fetch_names() == ["warfarin", "Coumadin"]
    assert "tty=IN+BN" in h.seen[1]


async def test_fetch_version_malformed_is_unavailable(tmp_path):
    d = _directory(tmp_path, {"version.json": _json({"nope": 1})})
    with pytest.raises(SourceUnavailable):
        await d.fetch_version()


async def test_offline_serves_cache_and_never_calls_out(tmp_path):
    warm = _directory(tmp_path, dict(WARFARIN))
    assert (await warm.resolve("warfarin")).keys == ("11289",)

    h = Handler({"": httpx.ConnectError("must not be called")})
    client = httpx.AsyncClient(transport=httpx.MockTransport(h))
    cold = RxNavDirectory(tmp_path, client=client, base_url="https://rx.test/REST",
                          offline=True, min_interval=0)
    assert (await cold.resolve("warfarin")).keys == ("11289",)
    with pytest.raises(SourceUnavailable):
        await cold.resolve("never seen")
    assert h.seen == []


async def test_offline_without_client_never_creates_one(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("client created while offline")
    monkeypatch.setattr(httpx, "AsyncClient", boom)
    d = RxNavDirectory(tmp_path, offline=True)
    with pytest.raises(SourceUnavailable):
        await d.resolve("warfarin")


async def test_corrupt_cache_file_is_not_trusted_offline(tmp_path):
    d = _directory(tmp_path, {"rxcui.json": _json({"idGroup": {}})})
    await d.resolve("x")
    (next(tmp_path.glob("*.json"))).write_text("<html>", encoding="utf-8")
    off = RxNavDirectory(tmp_path, offline=True)
    with pytest.raises(SourceUnavailable):
        await off.resolve("x")


def test_attribution_and_version(tmp_path):
    (tmp_path / "meta.json").write_text('{"rxnorm_version": "02-Nov-2026"}', encoding="utf-8")
    d = RxNavDirectory(tmp_path, offline=True)
    assert d.info.version == "02-Nov-2026" and d.info.attribution == NLM_ATTRIBUTION
    assert d.info.id == "rxnav"
    assert d.info.licence == "public (NLM terms of service)"
    assert "MED-RT contraindicated-class" in d.info.standing and d.info.standing.endswith("can be missing from them.")


def test_version_not_set_up_without_meta(tmp_path):
    assert RxNavDirectory(tmp_path, offline=True).info.version == "not set up"


def test_known_names(tmp_path):
    d = RxNavDirectory(tmp_path, offline=True)
    assert d.known_names() == []
    (tmp_path / "names.json").write_text('["warfarin", "Coumadin"]', encoding="utf-8")
    assert d.known_names() == ["warfarin", "Coumadin"]


async def test_fetch_names_keeps_ingredients_and_brands_of_four_or_more(tmp_path):
    d, _ = _directory_and_handler(tmp_path, {
        "allconcepts.json": _json({"minConceptGroup": {"minConcept": [
            {"rxcui": "1", "name": "iron", "tty": "IN"}, {"rxcui": "2", "name": "tin", "tty": "IN"},
            {"rxcui": "3", "name": "Tums", "tty": "BN"}, {"rxcui": "4", "name": "Abc", "tty": "BN"},
            {"rxcui": "5", "name": "aspirin 81 MG", "tty": "SCDC"}]}})})
    assert await d.fetch_names() == ["iron", "Tums"]
