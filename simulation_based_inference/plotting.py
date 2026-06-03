import time
from pathlib import Path
from typing import *

import numpy as np
import plotly.colors
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from lampe.data import JointLoader, JointDataset
from sbi.inference.posteriors.direct_posterior import DirectPosterior
from torch import Tensor
from torch.distributions import Distribution

from simulation_based_inference.coverage import *
from utility import Timer

__all__ = ['test_classification', 'my_coverage_plot', 'get_set_colorscale', 'get_set_ASML', 'my_corner_plot', 'mark_point', 'box_plot']


def my_coverage_plot(levels: Tensor, coverages: Tensor, color: str = None, legend: str = None, figure: go.Figure = None, **kwargs) -> go.Figure:
    """
        Copied from ``lampe.plots.coverage_plot`` and made into plotly plots
    """

    levels, coverages = torch.as_tensor(levels), torch.as_tensor(coverages)

    # Figure
    if figure is None:
        figure = go.Figure()

    # Plot
    if next(figure.select_traces(selector=dict(name='ideal_diagonal', type='scatter', mode='lines'), **kwargs), None) is None:
        figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='black', dash='dash', width=1), mode='lines', name='ideal_diagonal', showlegend=False), **kwargs)

    figure.add_trace(go.Scatter(x=levels, y=coverages, line=dict(color=color), mode='lines', name=legend), **kwargs)

    # for xaxes in figure.select_xaxes(**kwargs):
    #     xaxes.update(dict(range=[-0.1, 1.1], minor=dict(showgrid=True), title=r'Credible level'))
    # for yaxes in figure.select_yaxes(**kwargs):
    #     yaxes.update(dict(minor=dict(showgrid=True), title=r'Expected coverage'))

    figure.update_xaxes(range=[-0.1, 1.1], minor=dict(showgrid=True), title=r'Credible level', **kwargs)
    figure.update_yaxes(minor=dict(showgrid=True), title=r'Expected coverage', **kwargs)

    return figure


def test_classification(prior: Distribution, simulator: Callable, posterior: DirectPosterior, pdf_path: Path = None, epochs: int = 32, title='',
                        legend: Literal['inside', 'outside', 'none'] = 'inside', coverage_type: Literal['joined', 'original'] = 'original', show=True):
    estimator = build_ratio_estimation(JointLoader(prior, simulator, batch_size=256, vectorized=True), posterior, epochs)

    theta = prior.sample((1024,))
    x = simulator(theta)
    testset = JointDataset(theta, x)

    with torch.no_grad(), Timer("Sample from posterior model"):
        if coverage_type == 'original':
            samples = torch.stack([posterior.set_default_x(_x).sample((1024,)) for _x in x])
            title_extension = ''
        elif coverage_type == 'joined':
            theta_prime = prior.sample((len(theta),))
            x_prime = torch.stack([simulator(_theta) for _theta in theta_prime]).squeeze(1)
            theta_prime = torch.stack([posterior.set_default_x(_x).sample() for _x in x_prime]).squeeze(1)
            title_extension = ' joined'
        else:
            raise Exception(f"unknown coverage type: '{coverage_type}'")

    with torch.no_grad(), Timer("Calculating Coverage"):
        if coverage_type == 'original':
            npe_levels, npe_coverages = conditional_coverage(lambda theta, x: posterior.set_default_x(x).log_prob(theta), samples, testset)
        elif coverage_type == 'joined':
            npe_levels, npe_coverages = unconditional_coverage(lambda theta, x: posterior.set_default_x(x).log_prob(theta), x_prime=x_prime, theta_prime=theta_prime,
                                                               pairs=testset)

        if coverage_type == 'original':
            nre_levels, nre_coverages = conditional_coverage(estimator, samples, testset)
            TV_metric = expected_TV(estimator, testset, JointDataset(samples, x))
            KL_metric = expected_KL(estimator, testset)
        elif coverage_type == 'joined':
            nre_levels, nre_coverages = unconditional_coverage(estimator, x_prime=x_prime, theta_prime=theta_prime, pairs=testset)
            TV_metric = 'nan'
            KL_metric = 'nan'

    fig = make_subplots(cols=1, rows=1, horizontal_spacing=0.01, column_titles=[f'{title}TV={float(TV_metric):.3f} LK={float(KL_metric):.3f}'])

    fig = my_coverage_plot(npe_levels, npe_coverages, legend='class.' + title_extension, figure=fig, col=1, row=1, color=plotly.colors.DEFAULT_PLOTLY_COLORS[1])
    fig = my_coverage_plot(nre_levels, nre_coverages, legend='ratio' + title_extension, figure=fig, col=1, row=1, color=plotly.colors.DEFAULT_PLOTLY_COLORS[0])

    fig.update_yaxes(title_text='', showticklabels=False, col=2, row=1)

    if legend == 'none':
        fig.update_traces(showlegend=False)
    elif legend == 'inside':
        fig.update_layout(
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            ))
    fig.update_layout(height=200, width=300 if legend == 'outside' else 200,
                      # title_text=f'{title}TV={float(TV_metric):.3f} LK={float(KL_metric):.3f}',
                      boxmode='group',
                      boxgap=0.0,
                      boxgroupgap=0.0,
                      margin=dict(l=00, r=0, b=0, t=0, pad=0),
                      )

    if not show:
        return fig

    if pdf_path is not None:
        fig2 = px.scatter(x=[0, 1, 2, 3, 4], y=[0, 1, 4, 9, 16])
        fig2.write_image(pdf_path)

        time.sleep(1)
        fig.write_image(pdf_path)
    fig.show()
    print('#######')
    print('#######')
    print(f'{title}TV={float(TV_metric):.3f} LK={float(KL_metric):.3f}')
    print('#######')
    print('#######')


def get_set_colorscale(theta_test: Tensor, samples: Tensor, title: str = '', _ref_data: Union[Tensor, np.ndarray] = None, _ref_error: Tensor = None, title_2: str = '',
                       yaxes: list[int] = None, delta: bool = True, img_format: Literal['png', 'svg', 'jpeg', 'webp'] = 'svg') -> go.Figure:
    """
        Make a color-plot of the distribution of the samples similar to the get-set plot but displaying the distribution fully
    :param theta_test: label of the tested data with shape (test_size, theta_size)
    :param samples: predicted samples by the model with shape (test_size, sample_size, theta_size)
    :param title:
    :param _ref_data: reference prediction/ground truth with shape (test_size, theta_size)
    :param _ref_error:
    :param title_2:
    :param yaxes:
    :param delta:
    :param img_format: format which can be downloaded from html figure
    :return:
    """
    import numpy as np

    if yaxes is None:
        yaxes = [-5, 5]

    fig = make_subplots(cols=1, rows=1, horizontal_spacing=0.01, column_titles=[title])

    bins = np.linspace(yaxes[0], yaxes[1], 201)
    if delta:
        histograms = np.asarray([np.histogram((s - theta_test[_i])[:, 0], bins=bins)[0] for (_i, s) in enumerate(samples)])
    else:
        histograms = np.asarray([np.histogram(s, bins=bins)[0] for (_i, s) in enumerate(samples)])
    _sort_idx = np.argsort(theta_test[:, 0].flatten())
    histograms = histograms[_sort_idx]
    fig.add_trace(go.Heatmap(z=histograms.T, y=(bins[:-1] + bins[1:]) / 2, x=np.asarray(theta_test[:, 0]).flatten()[_sort_idx]))
    if _ref_data is not None:
        if delta:
            fig.add_trace(go.Scatter(y=_ref_data[:, -1] - np.asarray(theta_test[:, 0]).flatten(), x=np.asarray(theta_test[:, 0]).flatten(),
                                     error_y=dict(value=_ref_error, type='constant', visible=_ref_error is not None), mode='markers'))
        else:
            fig.add_trace(go.Scatter(y=_ref_data[:, -1], x=np.asarray(theta_test[:, 0]).flatten(), error_y=dict(value=_ref_error, type='constant', visible=_ref_error is not None),
                                     mode='markers'))
    if delta:
        fig.add_hline(y=0.0, line=dict(dash='dash', color='white', width=1), name='')
    else:
        fig.add_trace(go.Scatter(y=[np.min(np.asarray(theta_test[:, 0]).flatten()), np.max(np.asarray(theta_test[:, 0]).flatten())],
                                 x=[np.min(np.asarray(theta_test[:, 0]).flatten()), np.max(np.asarray(theta_test[:, 0]).flatten())],
                                 line=dict(dash='dash', color='white', width=1),
                                 mode='lines', showlegend=False))

    if _ref_error is None:
        fig.update_traces(error_y=None, selector=dict(type='scatter'))

    fig.update_xaxes(range=[np.min(np.asarray(theta_test[:, 0]).flatten()), np.max(np.asarray(theta_test[:, 0]).flatten())], title_text=r"$OV_{true}$", title_font_size=18)
    fig.update_yaxes(range=yaxes, title_text=r"$\Delta OV$" if delta else r"$OV_{pred}$", title_font_size=18)
    fig.update_layout(showlegend=True, title_text=title_2)
    fig.show(config={'toImageButtonOptions': {'format': img_format, 'filename': f'viewPrediction'}})
    return fig


def get_set_ASML(theta_test: Tensor, samples: Tensor, title: str = '', _ref_data: Union[Tensor, np.ndarray] = None, _ref_error: Tensor = None, title_2: str = '',
                 yaxes: list[int, int] = None, delta: bool = True, error_bars: bool = True, img_format: Literal['png', 'svg', 'jpeg', 'webp'] = 'svg') -> go.Figure:
    """
        Makes an ASML like get-set plot with errorbars only showing a few selected data points
    :param theta_test: label of the tested data with shape (test_size, theta_size)
    :param samples: predicted samples by the model with shape (test_size, sample_size, theta_size)
    :param title:
    :param _ref_data: reference prediction/ground truth with shape (test_size, theta_size)
    :param _ref_error:
    :param title_2:
    :param yaxes:
    :param delta: True - plot Delta vs True instead of Predicted vs True
    :param error_bars: show errorbars
    :param img_format: format which can be downloaded from html figure
    :return:
    """
    assert len(theta_test.shape) == 2, f"{len(theta_test.shape)} != 2"
    assert len(samples.shape) == 3, f"{len(samples.shape)} != 3"
    test_size, _, theta_size = samples.shape
    assert theta_test.shape == (test_size, theta_size), f"{theta_test.shape} != {(test_size, theta_size)}"
    if _ref_data is not None:
        assert len(_ref_data.shape) == 2, f"{len(_ref_data.shape)} != 2"
        assert _ref_data.shape[0] == test_size, f"{_ref_data.shape[0]} != {test_size}"

    import numpy as np
    _tmp = -float("inf")
    _sort_idx = np.argsort(theta_test[:, 0].flatten())

    _idx_few = torch.argmin(
        (theta_test[_sort_idx, 0:1] - torch.arange(start=torch.round(theta_test[_sort_idx[0], 0]).item(), end=torch.round(theta_test[_sort_idx[-1], 0]).item())[None, ...]).abs(),
        dim=0)
    # _idx_few = torch.as_tensor([np.isfinite(_x - (_tmp := _x)) if np.abs(_x - _tmp) > 1.0 else False for _x in theta_test[:, 0][_sort_idx]], dtype=torch.bool)
    _idx_few = _sort_idx[_idx_few]
    samples_mean = torch.mean(samples, dim=1)  # (1024, 1)
    samples_std = torch.std(samples, dim=1)  # (1024, 1)
    if yaxes is None:
        yaxes = [-5, 5]

    fig = make_subplots(cols=1, rows=1, horizontal_spacing=0.01, column_titles=[title])

    if delta:
        fig.add_trace(go.Scatter(y=(samples_mean[:, -1] - np.asarray(theta_test[:, 0]).flatten())[_idx_few], x=np.asarray(theta_test[:, 0][_idx_few]).flatten(),
                                 error_y=dict(array=samples_std[:, -1][_idx_few], type='data', visible=True), name="model", mode='markers'))
    else:
        fig.add_trace(go.Scatter(y=samples_mean[:, -1][_idx_few], x=np.asarray(theta_test[:, 0][_idx_few]).flatten(),
                                 error_y=dict(array=samples_std[:, -1][_idx_few], type='data', visible=True), name="model", mode='markers'))

    if _ref_data is not None:
        if delta:
            fig.add_trace(go.Scatter(y=(_ref_data[:, -1] - np.asarray(theta_test[:, 0]).flatten())[_idx_few], x=np.asarray(theta_test[:, 0][_idx_few]).flatten(),
                                     error_y=dict(value=_ref_error, type='constant', visible=_ref_error is not None), name="conv.", mode='markers'))
        else:
            fig.add_trace(go.Scatter(y=_ref_data[:, -1][_idx_few], x=np.asarray(theta_test[:, 0][_idx_few]).flatten(),
                                     error_y=dict(value=_ref_error, type='constant', visible=_ref_error is not None), name="conv.", mode='markers'))
    if delta:
        fig.add_hline(y=0.0, line=dict(dash='dash', color='black', width=1), name='')
    else:
        fig.add_trace(go.Scatter(y=[np.min(np.asarray(theta_test[:, 0]).flatten()), np.max(np.asarray(theta_test[:, 0]).flatten())],
                                 x=[np.min(np.asarray(theta_test[:, 0]).flatten()), np.max(np.asarray(theta_test[:, 0]).flatten())],
                                 line=dict(dash='dash', color='black', width=1),
                                 mode='lines', showlegend=False))

    if not error_bars:
        fig.update_traces(error_y=None, selector=dict(type='scatter'))

    fig.update_xaxes(range=[np.min(np.asarray(theta_test[:, 0]).flatten()), np.max(np.asarray(theta_test[:, 0]).flatten())], title_text=r"$OV_{true}$", title_font_size=18)
    fig.update_yaxes(range=yaxes, title_text=r"$\Delta OV$" if delta else r"$OV_{pred}$", title_font_size=18)
    fig.update_layout(showlegend=True, title_text=title_2)
    fig.show(config={'toImageButtonOptions': {'format': img_format, 'filename': f'viewPrediction'}})
    return fig


def box_plot(_theta: Union[Tensor, np.ndarray], _samples: Union[Tensor, np.ndarray], title: str = "", fig: go.Figure = None, row: int = 1, col: int = 1,
             box_name: str = r'$\theta_{0}$', box_x: str = r'$\theta_{0}$', show: bool = True):
    _samples = _samples.mean(1)
    assert _theta.shape == _samples.shape, f"Theta and samples do not match, got {_theta.shape} and {_samples.shape}"

    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    _DeltaOV = _samples - _theta

    if isinstance(_DeltaOV, torch.Tensor):
        _DeltaOV = _DeltaOV.numpy()

    if fig is None:
        fig = make_subplots(cols=1, rows=1, horizontal_spacing=0.01, column_titles=[title])
        fig.update_yaxes(title_text=r"$\Delta OV$", title_font_size=18)

    for _i in range(_DeltaOV.shape[1]):
        fig.add_trace(go.Box(y=_DeltaOV[:, _i], name=box_name.format(_i), x0=box_x), row=row, col=col)

    fig.update_layout(showlegend=False)

    if show:
        fig.show(config={'toImageButtonOptions': {'format': 'png', 'filename': f'viewPrediction'}})

    return fig


def credible_levels(hist: Tensor, creds: Tensor) -> Tensor:
    r"""Returns the levels of credibility region contours.

    Arguments:
        hist: An histogram.
        creds: The region credibilities.
    """

    x, _ = torch.sort(hist.flatten(), descending=True)
    cdf = x.cumsum(dim=0)
    idx = torch.searchsorted(cdf, creds * cdf[-1])

    return x[idx]


def gaussian_blur(img: Tensor, sigma: float = 1.0) -> Tensor:
    r"""Applies a Gaussian blur to an image.

    Arguments:
        img: An image array.
        sigma: The standard deviation of the Gaussian kernel.

    Returns:
        The blurred image.

    Example:
        >>> img = np.random.rand(128, 128)
        >>> gaussian_blur(img, sigma=2.0)
        array([...])
    """

    size = 2 * int(3 * sigma) + 1

    k = np.arange(size) - size / 2
    k = np.exp(-(k ** 2) / (2 * sigma ** 2))
    k = k / np.sum(k)

    smooth = lambda x: np.convolve(x, k, mode='same')

    for i in range(len(img.shape)):
        img = np.apply_along_axis(smooth, i, img)

    return torch.as_tensor(img)


def my_corner_plot(
        data: Tensor,
        weights: Tensor = None,
        domain: Tuple[Tensor, Tensor] = None,
        bins: Union[int, Sequence[int]] = 64,
        creds: Sequence[float] = (0.6827, 0.9545, 0.9973),
        color: Union[str, tuple] = None,
        smooth: float = 0,
        figure: go.Figure = None,
        legend: str = None,
        **kwargs,
) -> go.Figure:
    D = data.shape[-1]

    if type(bins) is int:
        bins = [bins] * D

    if domain is None:
        lower, upper = data.min(dim=0).values, data.max(dim=0).values
    else:
        lower, upper = map(torch.as_tensor, domain)

    bins = [
        torch.linspace(lower[i], upper[i], bins[i] + 1)
        for i in range(D)
    ]

    hists: List[List[Tensor]] = [[torch.empty(0) for _ in range(D)] for _ in range(D)]

    for i in range(D):
        for j in range(i + 1):
            if i == j:
                hist, _ = torch.histogram(
                    data[..., i],
                    bins=bins[i],
                    density=True,
                    weight=weights,
                )
            else:
                hist, _ = torch.histogramdd(
                    torch.stack([data[..., i], data[..., j]]).T,
                    bins=(bins[i], bins[j]),
                    density=True,
                    weight=weights,
                )

            hists[i][j] = hist

    creds = torch.as_tensor(creds).sort(descending=True)[0]
    creds = torch.cat((creds, torch.zeros(1)))
    # levels = (creds - creds.min()) / (creds.max() - creds.min())
    # levels = (levels[:-1] + levels[1:]) / 2

    if color is None:
        color = plotly.colors.DEFAULT_PLOTLY_COLORS[0]
    _r, _g, _b = plotly.colors.unlabel_rgb(color)

    if figure is None:
        figure = make_subplots(rows=D, cols=D, horizontal_spacing=0.004, vertical_spacing=0.004, shared_xaxes=True)
        figure.update_traces(diagonal_visible=True, showupperhalf=False)
        figure.update_layout(width=400, height=400)
        for ci in range(1, len(creds)):
            figure.add_trace(go.Contour(z=[[0]],
                                        showscale=False,
                                        showlegend=D != 1,
                                        visible=True,
                                        hoverinfo=None,
                                        name=f'{creds[ci - 1] * 100:.1f} %',
                                        line=dict(color=f"rgba({0}, {0}, {0}, {float(ci / len(creds))})", width=0),
                                        fillcolor=f"rgba({0}, {0}, {0}, {float(ci / len(creds))})",
                                        contours=dict(type="constraint",
                                                      operation="][",
                                                      value=[1, 2],
                                                      coloring="none")
                                        ), row=1, col=1)

    for i in range(D):
        for j in range(D):
            hist = hists[i][j]

            if j > i:
                continue

            if hist is None:
                continue

            if smooth > 0:
                hist = gaussian_blur(hist, smooth)

            ## Draw
            x, y = bins[j], bins[i]
            x = (x[1:] + x[:-1]) / 2
            y = (y[1:] + y[:-1]) / 2

            if j + 1 > 1:
                figure.update_yaxes(title_text='', showticklabels=False, row=i + 1, col=j + 1)
            elif i == j:
                figure.update_yaxes(title_text=r'$\theta_' + str(i) + '$', showticklabels=False, row=i + 1, col=j + 1)
            else:
                figure.update_yaxes(title_text=r'$\theta_' + str(i) + '$', row=i + 1, col=j + 1)
            if i + 1 < D:
                figure.update_xaxes(title_text='', showticklabels=False, row=i + 1, col=j + 1)
            else:
                figure.update_xaxes(title_text=r'$\theta_' + str(j) + '$', row=i + 1, col=j + 1)

            if i == j:
                figure.add_trace(go.Scatter(x=x, y=hist, line=dict(color=color, width=1), showlegend=i == 0, name=legend), row=i + 1, col=j + 1)
                # ax.plot(x, hist, color=color)

                # _, top = ax.get_ylim()
                # top = max(top, hist.max() * 1.0625)
                #
                # ax.set_xlim(left=bins[i][0], right=bins[i][-1])
                # ax.set_ylim(bottom=0.0, top=top)
            else:
                # levels = np.unique(credible_levels(hist, creds))
                # colorscales:
                # ['aggrnyl', 'agsunset', 'algae', 'amp', 'armyrose', 'balance',
                #  'blackbody', 'bluered', 'blues', 'blugrn', 'bluyl', 'brbg',
                #  'brwnyl', 'bugn', 'bupu', 'burg', 'burgyl', 'cividis', 'curl',
                #  'darkmint', 'deep', 'delta', 'dense', 'earth', 'edge', 'electric',
                #  'emrld', 'fall', 'geyser', 'gnbu', 'gray', 'greens', 'greys',
                #  'haline', 'hot', 'hsv', 'ice', 'icefire', 'inferno', 'jet',
                #  'magenta', 'magma', 'matter', 'mint', 'mrybm', 'mygbm', 'oranges',
                #  'orrd', 'oryel', 'oxy', 'peach', 'phase', 'picnic', 'pinkyl',
                #  'piyg', 'plasma', 'plotly3', 'portland', 'prgn', 'pubu', 'pubugn',
                #  'puor', 'purd', 'purp', 'purples', 'purpor', 'rainbow', 'rdbu',
                #  'rdgy', 'rdpu', 'rdylbu', 'rdylgn', 'redor', 'reds', 'solar',
                #  'spectral', 'speed', 'sunset', 'sunsetdark', 'teal', 'tealgrn',
                #  'tealrose', 'tempo', 'temps', 'thermal', 'tropic', 'turbid',
                #  'turbo', 'twilight', 'viridis', 'ylgn', 'ylgnbu', 'ylorbr',
                #  'ylorrd']
                levels = torch.unique(credible_levels(hist, creds))
                for ci in range(len(levels) - 1):
                    figure.add_trace(go.Contour(z=hist,
                                                x=x,
                                                y=y,
                                                showscale=False,
                                                showlegend=False,
                                                line=dict(width=1, color=f"rgba({_r}, {_g}, {_b}, {float(ci / len(levels))})"),
                                                fillcolor=f"rgba({_r}, {_g}, {_b}, {float(ci / len(levels))})",
                                                # fig.data[2].fillcolor = 'rgba' + fig.data[0].line.color[3:-1] + ', ' + str(transparency) + ')'
                                                contours=dict(type="constraint",
                                                              operation="][",
                                                              value=[levels[ci], levels[ci + 1]],
                                                              coloring="none")
                                                ), row=i + 1, col=j + 1)
                # cf = ax.contourf(
                #     x,
                #     y,
                #     hist,
                #     levels=levels,
                #     cmap=LinearAlphaColormap(color, levels, alpha=alpha),
                # )
                # ax.contour(cf, colors=color)
                #
                # if j > 0:
                #     ax.sharey(axes[i, j - 1])
                # else:
                #     ax.set_ylim(bottom=bins[i][0], top=bins[i][-1])

    return figure


def mark_point(
        figure: go.Figure,
        point: Tensor,
        color: str = 'black',
        linestyle: str = 'dash',
        linewidth: int = 2,
        marker: str = 'star-open',
        legend: str = None,
) -> None:
    _rows, _cols = figure._get_subplot_rows_columns()

    # Legend
    # if legend is not None:
    #     axes[0, -1].plot(
    #         [],
    #         [],
    #         color=color,
    #         linestyle=linestyle,
    #         marker=marker,
    #         solid_capstyle='butt',
    #         label=legend,
    #     )
    #
    #     axes[0, -1].legend(loc='upper right', frameon=False)

    # Plot
    legend_drawn = False
    for i in _rows:
        for j in range(1, i + 1):
            figure.add_vline(x=float(point[j - 1]), row=i, col=j, line=dict(color=color, dash=linestyle, width=linewidth), name=legend)

            if i != j:
                figure.add_hline(y=float(point[i - 1]), row=i, col=j, line=dict(color=color, dash=linestyle, width=linewidth))
                figure.add_trace(
                    go.Scatter(x=[point[j - 1]], y=[point[i - 1]], mode='markers', marker_symbol=marker, name=legend, line=dict(color=color, dash=linestyle, width=linewidth),
                               showlegend=not legend_drawn),
                    row=i, col=j)
                legend_drawn = True

    if not legend_drawn:
        shape = next(figure.select_shapes(selector=dict(name=legend)))
        if shape is not None:
            shape['showlegend'] = True


def plot_H5Datasets(*datasets: Path, data_label: Union[str, List[str]] = None, data_title: List[str] = None, figure: go.Figure = None, index: int = 0,
                    crop_data: Union[slice, np.lib.index_tricks.IndexExpression] = slice(None),
                    hightlight_col: int = 0,  # including, counted from left starting from 1 (0 to disable)
                    hightlight_row: int = 0,  # including, counted from bottom starting at 1 (0 to disable)
                    ):
    from h5py import File as H5File
    from scipy.special import kl_div
    import copy

    Apodization_blackmann_harris = lambda x, r=1: (0.35875 + 0.48829 * np.cos(np.pi * x) + 0.14128 * np.cos(2 * np.pi * x) + 0.01168 * np.cos(3 * np.pi * x)) * (x <= r)
    APODIZE_ALL = None

    _ref_dist = []
    _ref_bins = np.arange(255) - 0.5
    _num_datasets = len(datasets)
    assert _num_datasets > 0, f"expected more than {_num_datasets} datasets "
    if data_title is not None:
        assert len(data_title) == _num_datasets, f"data_title wrong length: {len(data_title)} != {_num_datasets}"

    if not isinstance(data_label, (tuple, list)):
        data_label = [data_label] * len(datasets)
    elif len(data_label) != len(datasets):
        raise RuntimeError(f"{len(data_label)} != {len(datasets)}")

    with H5File(datasets[0], 'r') as file:
        dataset_len, data_len, *img_shape = file[data_label[0]].shape

    if figure is None:
        print(dict(rows=data_len + 2, cols=_num_datasets))
        figure = make_subplots(rows=data_len + 2, cols=_num_datasets, column_titles=data_title, horizontal_spacing=0.004, vertical_spacing=0.004,
                               specs=[[{}] * _num_datasets, [{}] * _num_datasets, [dict(colspan=_num_datasets)] + [None] * (_num_datasets - 1),
                                      [dict(colspan=_num_datasets)] + [None] * (_num_datasets - 1)]
                               )
        figure.update_layout(
            # width=300 * _num_datasets, height=300 * data_len+20,
            # coloraxis_colorbar_thicknessmode='pixels', coloraxis_colorbar_thickness=20,
            margin=dict(l=0, r=0, t=20, b=0),
        )
    from tqdm import tqdm
    for col_idx, (data, label) in (pBar := tqdm(enumerate(zip(datasets, data_label), start=1), total=len(datasets))):
        with H5File(data, 'r') as f:
            point = f[label][index][crop_data]
            from utility import print_warn
            print_warn(f"{point.shape = } | {point.dtype = }")
            count, _ref_bins = np.histogram(f[label][()].flatten(), bins=200 if _ref_bins is None else _ref_bins, density=True)
            pBar.set_postfix_str(f"matrix norm: {np.linalg.norm(f[label][()].reshape(-1, 256 ** 2), ord='fro'): >20} "
                                 f"| norm: {np.linalg.norm(f[label][()].reshape(f[label].shape[0], -1), ord=2, axis=(1,)).mean(): >20}")
            _ref_dist.append(copy.deepcopy(count))
            # if _ref_dist is None:
            #     _ref_dist = [copy.deepcopy(count)]
            #     _ref_bins = copy.deepcopy(bins)
            # else:
            #     _kl = []
            #     _kl_text = []
            #     for _i, _r in enumerate(_ref_dist):
            #         _kl.append(np.sum((_temp := kl_div(count.flatten(), _r.flatten()))[~np.isinf(_temp)]))
            #         _kl_text.append(f"{data_title[col_idx - 1]}/{data_title[_i]}")
            #     _kl_div.append(_kl)
            #     _kl_div_text.append(_kl_text)
            #     _ref_dist.append(copy.deepcopy(count))
            figure.add_trace(
                go.Scatter(x=_ref_bins, y=count,
                           line=dict(width=2, shape='hvh', color=(c := plotly.colors.DEFAULT_PLOTLY_COLORS[(col_idx - 1) % len(plotly.colors.DEFAULT_PLOTLY_COLORS)])),
                           legendgroup=f"{data_title[col_idx - 1]}", name=f'{data_title[col_idx - 1]}'),
                row=data_len + 1, col=1)
            figure.add_trace(
                go.Scatter(x=_ref_bins, y=count, line=dict(width=2, shape='hvh', color=c), legendgroup=f"{data_title[col_idx - 1]}", name=f'{data_title[col_idx - 1]}',
                           showlegend=False),
                row=data_len + 2, col=1)

        if hasattr(point, 'numpy'):
            point = point.numpy()

        if np.iscomplexobj(point):
            point = np.abs(point) ** 2

        if APODIZE_ALL is not None:
            point = np.fft.fftshift(np.fft.fft2(np.sqrt(point)))
            _x, _y = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256))
            _mask = Apodization_blackmann_harris(np.sqrt(_x ** 2 + _y ** 2), np.sqrt(APODIZE_ALL / 10))
            point = np.abs(np.fft.ifft2(np.fft.ifftshift(point * _mask))) ** 2

        for row_idx in range(point.shape[0]):
            figure.add_trace(go.Heatmap(
                z=point[row_idx],
                name=f"Dataset {col_idx} Image {row_idx + 1}",
                colorscale='Viridis',
                showscale=False,  # col_idx == 1 and row_idx == 0
                # coloraxis='coloraxis',
            ), row=row_idx + 1, col=col_idx)

    figure.update_yaxes(showticklabels=False, row=1)
    figure.update_yaxes(showticklabels=False, row=2)
    figure.update_yaxes(title_text=f"APODIZED {APODIZE_ALL}" if APODIZE_ALL else "", row=1, col=1)
    figure.update_yaxes(title_text=f"APODIZED {APODIZE_ALL}" if APODIZE_ALL else "", row=2, col=1)
    figure.update_xaxes(showticklabels=False)

    figure.update_yaxes(showticklabels=True, col=1)

    figure.update_xaxes(scaleanchor="y", row=1)
    figure.update_xaxes(scaleanchor="y", row=2)
    figure.update_yaxes(scaleanchor="x", row=1)
    figure.update_yaxes(scaleanchor="x", row=2)
    figure.update_yaxes(type="log", row=3)

    figure.update_layout(legend=dict(x=1.07))

    figure.show()

    assert len(_ref_dist) == len(data_title), f"{len(_ref_dist)} == {len(data_title)}"
    _kl_div = []
    _kl_text = []
    for _j in range(len(_ref_dist)):
        _t = []
        _t_text = []
        for _i in range(_j):
            _t.append(np.sum((_temp := kl_div(_ref_dist[_i].flatten(), _ref_dist[_j].flatten()))[~np.isinf(_temp)]))
            _t_text.append(f"{data_title[_i]}, {data_title[_j]}")
        if len(_t) > 0:
            _kl_div.append(_t)
            _kl_text.append(_t_text)

    figure = make_subplots(rows=1, cols=1)
    figure.add_trace(
        go.Heatmap(z=[_ele + [None] * (len(data_title) - len(_ele) - 1) for _ele in _kl_div],
                   x=data_title[:-1],
                   y=data_title[1:],
                   texttemplate="%{text}",
                   colorscale='reds',
                   text=[np.round(_kl, 2) for _kl in _kl_div],
                   xgap=3,
                   ygap=3,
                   ), row=1, col=1)
    figure.update_xaxes(scaleanchor="y1", row=1, col=1)
    figure.update_yaxes(autorange='reversed', row=1, col=1)
    figure.update_layout(title_text=f"pairwise KL Divergence (excluding diagonal)",
                         xaxis_showgrid=False,
                         yaxis_showgrid=False,
                         )
    for _col in range(len(data_title[1:])):
        if _col % 2:
            continue
        figure.add_shape(
            type='rect',
            x0=_col - 0.5,
            y0=-0.5,
            x1=_col + 0.5,
            y1=len(data_title) - 1.5,
            line_color='grey',
            fillcolor='grey',
            line_width=2,
            opacity=0.15,
            layer='between',
        )

    figure.add_shape(
        type='rect',
        x0=-0.5,
        y0=len(data_title) - hightlight_row - 1.5,
        x1=hightlight_col - 0.5,
        y1=len(data_title) - 1.5,
        line_color='black',
        # fillcolor='grey',
        line_width=1,
        layer='between',
    )
    figure.show()
