"""
regression tests for functions that used to raise on pandas 2
"""
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import hhpy.ds as hds  # noqa: E402
import hhpy.ipython as hi  # noqa: E402
import hhpy.plotting as hpt  # noqa: E402


@pytest.fixture
def df():
    return pd.DataFrame({
        'g': ['a'] * 5 + ['b'] * 4 + ['c'] * 3,
        'h': ['u', 'v'] * 6,
        'x': np.arange(12.),
        'y': 2 * np.arange(12.) + 1,
        't': pd.date_range('2020-01-01', periods=12),
    })


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def test_top_n(df):
    assert hds.top_n(df['g'], 2) == ['a', 'b']
    # ties are broken by value
    assert hds.top_n(pd.Series(['b', 'a', 'c', 'c']), 2) == ['c', 'a']


def test_top_n_coding(df):
    assert hds.top_n_coding(df['g'], 2).tolist() == ['a'] * 5 + ['b'] * 4 + ['other'] * 3


def test_df_count(df):
    out = hds.df_count('g', df)
    assert out['g'].tolist() == ['a', 'b', 'c']
    assert out['count'].tolist() == [5, 4, 3]


def test_df_p(df):
    out = hds.df_p('y', 'g', df)
    assert len(out) == 6
    assert out['p'].between(0, 1).all()


def test_df_p_single_level(df):
    assert hds.df_p('y', 'g', df[df['g'] == 'a']).empty


def test_df_agg(df):
    out = hds.df_agg('y', 'g', df)
    assert out['count'].tolist() == [5, 4, 3]
    assert out['mean'].tolist() == [5.0, 14.0, 21.0]


def test_df_rmsd(df):
    out = hds.df_rmsd('x', df, groups=['g']).iloc[0]
    assert (out['maxlevel'], out['maxcount'], out['count']) == ('a', 5, 12)


def test_qagg(df):
    out = hds.qagg(df[['g', 'y']], 'g')
    assert out.columns.tolist() == ['g', 'y_mean', 'y_std']


def test_get_columns(df):
    assert list(hds.get_columns(df, dtype=np.number)) == ['x', 'y']


def test_lr(df):
    out = hds.lr(df, 'x', 'y', do_print=False).iloc[0]
    assert (out['y_slope'], out['y_int']) == pytest.approx((2, 1))


@pytest.mark.parametrize('t', ['t', 'x'])
def test_time_reg(df, t):
    out = hds.time_reg(df, t=t, y='y', window=5)
    assert out['y_slope'].iloc[-1] == pytest.approx(2)


def test_resample_groupby(df):
    out = hds.resample(df[['g', 'x']], rule=4, on=None, groupby='g')
    assert out.loc[('a', 0.0), 'x'] == 1.5
    assert out.loc[('c', 8.0), 'x'] == 10.0


def test_resample_skips_text_columns(df):
    out = hds.resample(df[['g', 'x']], rule=6)
    assert out['x'].tolist() == [2.5, 8.5]


@pytest.mark.parametrize('x', ['x', 'y'])
def test_rolling_lfit(df, x):
    expected = df[x].tolist()[2:]
    assert hds.rolling_lfit(df[x], 4).tolist()[2:] == pytest.approx(expected)
    assert hds.rolling_lfit(x, 4, df=df, groupby='h').dropna().size == 8


def test_get_df_corr_skips_text_columns(df):
    out = hds.get_df_corr(df[['g', 'x', 'y']])
    assert out['corr'].tolist() == pytest.approx([1])


def test_heatmap(df):
    ax = hpt.heatmap('g', 'h', 'y', data=df)
    assert [_.get_text() for _ in ax.get_yticklabels()] == ['a', 'b', 'c']


def test_corrplot_skips_text_columns(df):
    hpt.corrplot(df[['g', 'x', 'y']])


@pytest.mark.parametrize('kwargs', [{}, {'hue': 'h'}])
def test_countplot(df, kwargs):
    assert hpt.countplot(data=df, x='g', **kwargs).patches


def test_ordered_levels_by_count(df):
    assert hpt._get_ordered_levels(df, 'g', 'count') == ['c', 'b', 'a']


def test_q_barplot(df):
    assert [_.get_height() for _ in hpt.q_barplot(df['g']).patches] == [5, 4, 3]


def test_aggplot2d(df):
    ax = hpt.aggplot2d('g', 'y', data=df)
    assert ax.lines[0].get_ydata().tolist() == [5.0, 14.0, 21.0]


def test_wide_notebook(monkeypatch):
    shown = []
    monkeypatch.setattr(hi, 'display', shown.append)
    hi.wide_notebook(80)
    assert shown[0].data == '<style>.container { width:80% !important; }</style>'
