"""
regression tests for functions that used to raise on the supported libraries
"""
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

import hhpy.ds as hds  # noqa: E402
import hhpy.ipython as hi  # noqa: E402
import hhpy.main as hm  # noqa: E402
import hhpy.modelling as hmd  # noqa: E402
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


def test_outlier_to_nan():
    data = pd.DataFrame({'g': ['a'] * 20 + ['b'] * 20, 'v': np.arange(40.)})
    data.loc[10, 'v'] = 1000.
    out = hds.outlier_to_nan(data, 'v', groupby='g', std_cutoff=2)
    assert np.isnan(out[10])
    # the inner points of the other group are kept, the input is not modified
    assert out[21:39].tolist() == data['v'][21:39].tolist()
    assert data.loc[10, 'v'] == 1000.
    assert np.isnan(hds.outlier_to_nan(data, 'v', std_cutoff=2)[10])


def test_butter_pass_filter_default_is_lowpass(df):
    np.testing.assert_allclose(hds.butter_pass_filter(df['x'], 1, 10, 3),
                               hds.butter_pass_filter(df['x'], 1, 10, 3, btype='lowpass'))


def test_get_accuracy_with_lists():
    assert hds.get_accuracy([1, 2, 3, 4], [1, 2, 3, 5]) == .75


def test_get_repr_without_attributes():
    with pytest.warns(UserWarning):
        assert hm.get_repr([1, 2]) == '{Unnamed}()'


def test_floor_and_ceil_signif():
    assert hm.floor_signif(1234.567, 2) == 1200
    assert hm.ceil_signif(1234.567, 2) == 1300


def test_list_flatten_ragged():
    assert hm.list_flatten([[1, 2], [3, [4]]]) == [1, 2, 3, 4]


def test_dict_inv_default():
    assert hm.dict_inv({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}


def test_to_and_read_hdf(df, tmp_path):
    path = str(tmp_path / 'f.h5')
    hm.to_hdf(df, path, key='data', do_print=False)
    pd.testing.assert_frame_equal(hm.read_hdf(path, do_print=False), df)


def test_ax_tick_linebreaks_defaults(df):
    df.groupby('g')['y'].mean().plot.bar()
    hpt.ax_tick_linebreaks()
    assert hpt.insert_linebreak('abcdef') == 'abcdef'


def test_hi_highlight(df):
    for func in [hi.highlight_max, hi.highlight_min, hi.highlight_max_min]:
        assert 'background-color' in func(df[['x', 'y']]).to_html()


def test_rmsdplot_hue(df):
    assert hpt.rmsdplot('y', df, groups=['g'], hue='h').patches


def test_bubbleplot_more_rows_than_palette():
    data = pd.DataFrame({'x': np.arange(40.), 'y': np.arange(40.), 's': 1., 'hue': 'a'})
    for palette in [None, 'red']:
        ax = hpt.bubbleplot('x', 'y', 'hue', 's', data=data, palette=palette)
        assert len(ax.collections[-1].get_offsets()) == 40
        plt.close('all')


@pytest.mark.parametrize('label', [None, 'name'])
def test_from_to_plot_and_vlineplot(label):
    data = pd.DataFrame({'x_from': [0, 2], 'x_to': [1, 3], 'x': [4, 5], 'name': ['a', 'b']})
    assert len(hpt.from_to_plot(data, label=label).collections) == 2
    plt.close('all')
    assert len(hpt.vlineplot(data, label=label).lines) == 2


def test_get_coefs(df):
    model = hmd.Model(LinearRegression())
    model.fit(['x'], 'y', df=df)
    for _model in [model, LinearRegression().fit(df[['x']], df['y'])]:
        out = hmd.get_coefs(_model, ['x']).set_index('feature')['coef']
        np.testing.assert_allclose([out['x'], out['intercept']], [2, 1])


def _models(df):
    return hmd.Models(LinearRegression(), df=df[['x', 'y']].copy(), y_ref='y', X_ref=['x'])


def test_models_k_split_predict(df):
    models = _models(df)
    models.k_split(k=3)
    models.fit()
    assert len(models.predict(return_type='DataFrame')) == len(df)


def test_models_scoreplot(df):
    models = _models(df)
    models.train(k=3, do_print=False)
    fig, ax = models.scoreplot(return_fig_ax=True)
    assert all(_.patches for _ in fig.axes)
    models.scoreplot()
