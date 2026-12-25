from collections import Counter
import pandas as pd

from western_credits import PREFIX, links, digest, read


def test_page_labels():
    example = """
    <a href="https://doi.org/10.1029/2018EO104623">Processing reference</a>
    DOI link for this station <a href="https://doi.org/10.1234/ABC">data</a>
    DOI link for this station <a href="https://dx.doi.org/10.1234/ABC">data</a>
    DOI link for this station <a href="https://doi.org/10.9999/lorem-ipsum">data</a>
    """
    assert links(example) == ["10.1234/ABC", "10.9999/lorem-ipsum"]


def test_identifiers():
    obj = read(PREFIX / "summary.json")
    for k in ("stations.csv", "citations.csv"):
        assert digest(PREFIX / k) == obj["sources"][k]
    stations = pd.read_csv(PREFIX / "stations.csv", dtype=str, keep_default_na=False)
    citations = pd.read_csv(PREFIX / "citations.csv", dtype=str, keep_default_na=False)
    assert len(stations) == 432 and stations.station.is_unique
    assert stations.groupby("role").size().to_dict() == {
        "daily_query": 100,
        "hourly_query": 150,
        "reference": 182,
    }
    counted = Counter(d for v in stations.identifiers for d in v.split(" | ") if d)
    assert len(counted) == obj["doi"] == 188
    assert counted == Counter(citations.doi)
    assert all(citations.title.str.len() > 0)
    assert all(stations.loc[stations.status != "200", "doi_count"] == "0")
