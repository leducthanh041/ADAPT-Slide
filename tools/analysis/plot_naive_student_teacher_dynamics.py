"""Plot cached ADAPT-Slide dynamics using the CAST-Slide figure layout."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--landscape-3d", action="store_true",
                        help="Render a separate 3D PCA-slice variant; preserve the 2D figure")
    args = parser.parse_args()
    out = args.output_dir
    raw = np.load(out / "landscape.npz")
    with (out / "checkpoint_metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    with (out / "wsi_manifest.csv").open() as stream:
        counts = Counter(int(row["task"]) for row in csv.DictReader(stream))
    tasks = ["BRCA", "RCC", "NSCLC", "ESCA", "TGCT", "CESC"]
    markers = ["s", "^", "P", "v", "h", "X"]
    edges = np.r_[0, np.cumsum([counts[t] for t in range(6)])]
    starts = []
    for slide in edges[:-1]:
        found = np.flatnonzero(raw["marks"][:, 0] == slide)
        if len(found) != 1:
            raise ValueError(f"Expected one cached task-start checkpoint at WSI {slide}")
        starts.append(int(found[0]))
    models = [("student", "Student", "#D51E36", "-", "o"),
              ("teacher", "EMA Observer", "#1745C9", "--", "D")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig = plt.figure(figsize=(24, 12.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.025, 1.45],
                            left=.065, right=.975, bottom=.36, top=.88, wspace=.30)
    left = grid[0, 0].subgridspec(1, 2, width_ratios=[1, .022], wspace=.035)
    ax = fig.add_subplot(left[0, 0])
    cax = fig.add_subplot(left[0, 1])
    curve = fig.add_subplot(grid[0, 1])
    x = np.linspace(raw["x"][0], raw["x"][-1], 300)
    y = np.linspace(raw["y"][0], raw["y"][-1], 300)
    xx, yy = np.meshgrid(x, y)
    # Interpolation affects the display only, not the measured loss values.
    interp = RegularGridInterpolator((raw["y"], raw["x"]), raw["loss"])
    zz = interp(np.column_stack((yy.ravel(), xx.ravel()))).reshape(xx.shape)
    levels = np.linspace(raw["loss"].min(), raw["loss"].max(), 65)

    def background(panel):
        image = panel.contourf(x, y, zz, levels=levels, cmap="turbo")
        panel.contour(x, y, zz, levels=levels[::6], colors="white", alpha=.2, linewidths=.5)
        return image

    surface = background(ax)
    zoom = ax.inset_axes([.56, .11, .40, .32])
    background(zoom)
    for key, name, color, style, end in models:
        xy = raw[key + "_xy"]
        for panel, lw in [(ax, 1.9), (zoom, 1.7)]:
            line, = panel.plot(*xy.T, color=color, ls=style, lw=lw, zorder=4)
            line.set_path_effects([pe.Stroke(linewidth=lw + 1.4, foreground="white"), pe.Normal()])
        for i in range(1, len(xy), max(1, len(xy) // 22)):
            ax.annotate("", xy=xy[i], xytext=xy[i-1], zorder=5,
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.7,
                                        mutation_scale=20, shrinkA=0, shrinkB=0))
        for i in range(1, len(xy)):
            a, b = xy[i-1], xy[i]
            if (np.all((xy[i-1:i+1, 0] >= -.055) & (xy[i-1:i+1, 0] <= .085))
                    and np.all((xy[i-1:i+1, 1] >= -.055) & (xy[i-1:i+1, 1] <= .06))
                    and np.linalg.norm(b - a) > .003):
                zoom.annotate("", xy=a + .75 * (b - a), xytext=a + .35 * (b - a),
                              zorder=5, arrowprops=dict(arrowstyle="->", color=color,
                              lw=1.4, mutation_scale=14, shrinkA=0, shrinkB=0))
        ax.scatter(*xy[-1], c=color, marker=end, s=115, edgecolors="black", zorder=8)
        for task, index in enumerate(starts):
            point = xy[index]
            panel = zoom if -.055 <= point[0] <= .085 and -.055 <= point[1] <= .06 else ax
            panel.scatter(*point, marker=markers[task], s=85, facecolors="white",
                          edgecolors=color, linewidths=1.5, zorder=7)
    for panel in (ax, zoom):
        panel.scatter(0, 0, marker="*", s=150, facecolors="white", edgecolors="black", zorder=9)
    zoom.set(xlim=(-.055, .085), ylim=(-.055, .06))
    zoom.xaxis.set_major_locator(MaxNLocator(3))
    zoom.yaxis.set_major_locator(MaxNLocator(3))
    zoom.tick_params(labelsize=17, length=4)
    zoom.set_title("Task-arrival detail", fontsize=21, pad=9)
    zoom.set_xlabel("PC1", fontsize=19, labelpad=2)
    zoom.set_ylabel("PC2", fontsize=19, labelpad=2)
    ax.indicate_inset_zoom(zoom, edgecolor=".2", alpha=.7)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]),
           xlabel="", ylabel="")
    cb = fig.colorbar(surface, cax=cax)
    cb.locator = MaxNLocator(6)
    cb.formatter = FormatStrFormatter("%.3f")
    cb.update_ticks()
    cb.ax.tick_params(labelsize=22)
    cb.ax.set_title("CE", fontsize=29, pad=14)

    for task, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        curve.axvspan(left, right, color=("#EDF3F8" if task % 2 == 0 else "#FFFFFF"), zorder=0)
        if task:
            curve.axvline(left, color=".45", lw=.9, ls=":", zorder=1)
        if task in (3, 4):
            curve.annotate(tasks[task], xy=((left + right) / 2, 1),
                           xycoords=curve.get_xaxis_transform(),
                           xytext=(-45, 28) if task == 3 else (38, 78),
                           textcoords="offset points", ha="center", va="bottom",
                           fontsize=24, annotation_clip=False,
                           arrowprops=dict(arrowstyle="-", color=".4", lw=.9))
        else:
            curve.text((left + right) / 2, 1.02, tasks[task],
                       transform=curve.get_xaxis_transform(),
                       ha="center", va="bottom", fontsize=24)
    for key, name, color, style, end in models:
        rows = sorted((row for row in metrics if row["model"] == key),
                      key=lambda row: int(row["checkpoint"]))
        if [int(row["slides"]) for row in rows] != raw["marks"][:, 0].astype(int).tolist():
            raise ValueError(f"Checkpoint alignment mismatch for {key}")
        loss = np.array([float(row["all_task_ce"]) for row in rows])
        curve.plot(raw["marks"][:, 0], loss, color=color, ls=style, lw=2.2,
                   marker=".", markersize=3, zorder=3)
        for task, index in enumerate(starts):
            curve.scatter(edges[task], loss[index], marker=markers[task], s=170,
                          facecolors="white", edgecolors=color, linewidths=2, zorder=5)
        curve.scatter(edges[-1], loss[-1], marker=end, c=color, edgecolors="black", s=170, zorder=6)
    curve.set(xlim=(0, edges[-1]), xlabel="Test-stream WSIs processed",
              ylabel="All-task cross-entropy (task-balanced)")
    curve.yaxis.set_label_position("left")
    for panel in (ax, curve):
        panel.xaxis.label.set_fontsize(25)
        panel.yaxis.label.set_fontsize(25)
        panel.tick_params(labelsize=21)
    curve.grid(axis="y", alpha=.2)
    curve.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=color, ls=style, lw=2.2, label=name)
               for _, name, color, style, _ in models]
    handles += [Line2D([], [], marker=m, ls="none", markerfacecolor=c,
                       markeredgecolor="black", markersize=12, label=label)
                for m, c, label in [("*", "white", "Shared start"),
                                     ("o", models[0][2], "Student end"),
                                     ("D", models[1][2], "Observer end")]]
    handles += [Line2D([], [], marker=m, ls="none", markerfacecolor="white",
                       markeredgecolor=".2", markersize=12, label=f"{task} arrives")
                for task, m in zip(tasks, markers)]
    if args.landscape_3d:
        slot = ax.get_subplotspec()
        ax.remove()
        ax = fig.add_subplot(slot, projection="3d", computed_zorder=False)
        gx, gy = np.meshgrid(raw["x"], raw["y"])
        surface3d = ax.plot_surface(gx, gy, raw["loss"], cmap="turbo", alpha=.62,
                                   shade=False, linewidth=.25,
                                   edgecolor=(1, 1, 1, .12), zorder=1)
        zrange = float(np.ptp(raw["loss"]))
        lift = zrange * .006
        for key, name, color, style, end in models:
            xy = raw[key + "_xy"]
            z = interp(xy[:, ::-1]) + lift
            line, = ax.plot(xy[:, 0], xy[:, 1], z, c=color, ls=style,
                            lw=2.6, zorder=5)
            # Overlay the projected paths for legibility without changing their heights.
            line.set_path_effects([pe.Stroke(linewidth=4.1, foreground="white"), pe.Normal()])
            for i in range(1, len(xy), max(1, len(xy) // 15)):
                a = np.r_[xy[i-1], z[i-1]]
                b = np.r_[xy[i], z[i]]
                delta = .38 * (b - a)
                start = a + .35 * (b - a)
                ax.quiver(*start, *delta, color=color, linewidth=1.4,
                          arrow_length_ratio=.5, normalize=False, zorder=6)
            ax.scatter(xy[-1, 0], xy[-1, 1], z[-1], marker=end, c=color,
                       s=90, edgecolors="black", depthshade=False, zorder=9)
            for task, index in enumerate(starts):
                ax.scatter(xy[index, 0], xy[index, 1], z[index], marker=markers[task],
                           s=65, facecolors="white", edgecolors=color, linewidths=1.4,
                           depthshade=False, zorder=8)
        ax.scatter(0, 0, float(interp([[0, 0]])[0]) + lift, marker="*",
                   s=170, c="white", edgecolors="black", depthshade=False, zorder=10)
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]),
               xlabel="Parameter PC1", ylabel="Parameter PC2", zlabel="")
        ax.view_init(elev=52, azim=-65)
        ax.set_box_aspect((1.15, 1, .55), zoom=1.02)
        ax.tick_params(labelsize=11, pad=1)
        ax.zaxis.set_major_locator(MaxNLocator(4))
        ax.zaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
            axis.label.set_fontsize(13)
        cb.update_normal(surface3d)
        cb.locator = MaxNLocator(6)
        cb.formatter = FormatStrFormatter("%.3f")
        cb.update_ticks()
    else:
        ax.set_box_aspect(.8)
    curve.set_box_aspect(.8 * 1.05 / 1.45)
    fig.canvas.draw()
    if not args.landscape_3d:
        box = ax.get_position()
        ax.set_box_aspect(None)
        ax.set_position([box.x0 - .025, box.y0 - .025,
                         box.width + .025, box.height + .025])
        fig.canvas.draw()
    box = ax.get_position()
    cax.set_position([box.x1 + (.035 if args.landscape_3d else .007),
                      box.y0, .007, box.height])
    caption_y = min(ax.get_position().y0, curve.get_position().y0) - .105
    for panel, title in [(ax, "(a) Parameter trajectories" + (" (PCA slice)" if args.landscape_3d else "")),
                         (curve, "(b) Post-hoc evaluation CE")]:
        box = panel.get_position()
        fig.text((box.x0 + box.x1) / 2, caption_y, title,
                 ha="center", va="center", fontsize=28)
    legend_rows = [(handles[:5], .18), (handles[5:], .09)]
    for row, ypos in legend_rows:
        fig.legend(handles=row, loc="center", bbox_to_anchor=(.055, ypos, .92, .025),
                   ncol=len(row), mode="expand", fontsize=28, frameon=False,
                   borderaxespad=0, handlelength=1.25, handletextpad=.6, markerscale=2.1)
    for suffix in ("png", "pdf"):
        variant = "_3d" if args.landscape_3d else ""
        path = out / f"adapt_slide_naive_student_teacher_dynamics{variant}.{suffix}"
        fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=.08)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
