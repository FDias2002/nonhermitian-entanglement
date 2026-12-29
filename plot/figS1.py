"""Figure S1: number of imaginary Dirac points in the (Delta, kappa) plane,
with flux (a) and without (b)."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
import model as s2    # noqa: E402

s2.DATA = os.path.join(HERE, '..', 'data', 'figS1')
NAME = 'figS1_phase'


def draw():
    import matplotlib.pyplot as plt
    H = 1.90
    fig = fs.figure(fs.W2, H)
    axc = fs.add_axes_in(fig, 0.56, 0.40, 2.70, 1.24)
    axd = fs.add_axes_in(fig, 4.22, 0.40, 2.70, 1.24)
    s2.draw_plane(axc, 'c')
    s2.draw_plane(axd, 'd')
    for ax in (axc, axd):
        for t in list(ax.texts):
            if t.get_text() == '(b)':
                t.remove()
    fs.panel_label(axc, 'a', title=r'With flux, $\theta=\pi/2$', x_in=0.04, y_in=H - 0.17)
    fs.panel_label(axd, 'b', title=r'Without flux, $\theta=0$', x_in=3.74, y_in=H - 0.17)
    os.makedirs(os.path.join(HERE, '..', 'figures'), exist_ok=True)
    fs.save(fig, os.path.join(HERE, '..', 'figures'), 'figS1')
    plt.close(fig)

if __name__ == '__main__':
    draw()
