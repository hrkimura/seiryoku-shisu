import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import age_standardize as a  # noqa: E402


@pytest.mark.parametrize("age,b", [(13, None), (14, 14), (19, 14), (20, 20), (34, 30), (80, 80), (89, 85), (95, 90)])
def test_bin_of(age, b):
    assert a.bin_of(age) == b


@pytest.mark.parametrize("s,v", [("00歳", 0), ("34歳", 34), ("80歳以上", 80), ("07_30～34歳", 7)])
def test_age_of(s, v):
    assert a.age_of(s) == v


RATES = pd.Series({lo: 100.0 * (k + 1) for k, (lo, _) in enumerate(a.BINS)})


def test_expected_uses_bins_and_ignores_children():
    fa = pd.DataFrame({"age": [10, 15, 22, 95], "sex": ["男", "女", "男", "女"], "n": [1e5, 1e5, 2e5, 1e5]})
    # 15歳→100、22歳→200×2、95歳→1600、10歳は対象外
    assert a.expected(fa, RATES) == pytest.approx(100 + 400 + 1600)


def test_sex_adjusted_reduces_to_expected_when_neutral():
    fa = pd.DataFrame({"age": [15, 15, 40], "sex": ["男", "女", "男"], "n": [1e5, 1e5, 3e5]})
    assert a.sex_adjusted(fa, RATES, female_share=0.5, jp_male_share=0.5) == pytest.approx(a.expected(fa, RATES))
    hi = a.sex_adjusted(fa, RATES, female_share=0.2, jp_male_share=0.5)
    assert hi > a.expected(fa, RATES)  # 男が多い集団は性別で補正すると期待値が上がる


def test_japan_rates_and_overall():
    c, r = a.japan_counts_rates()
    assert r[14] == pytest.approx(341.5) and r[90] == pytest.approx(31.1)
    assert c.sum() == pytest.approx(191826)
    assert 160 < a.overall_rate() < 185


def test_sex_adjusted_default_population_share():
    fa = pd.DataFrame({"age": [15], "sex": ["女"], "n": [1e5]})
    assert a.sex_adjusted(fa, RATES, female_share=0.2) == pytest.approx(100 * 0.2 / 0.51)
