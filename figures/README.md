# Figures and animations

All of them are made from stored results and real designs with the scripts in [studies](../studies/README.md).

| content | documentation | presentation | LinkedIn and other feeds |
|---|---|---|---|
| Four designs for one request | [opening.gif](opening.gif) | [opening.mp4](opening.mp4), 1920 x 1080 | [opening_portrait.mp4](opening_portrait.mp4), 1080 x 1350 |
| Structure follows a changing request | [sweep.gif](sweep.gif) | [sweep.mp4](sweep.mp4), 1920 x 1080 | same video |
| Design loop and training | [architecture.png](architecture.png) | [PDF](vector/architecture.pdf), [SVG](vector/architecture.svg) | PNG, 1920 x 1330 |
| Different designs for one request | [diversity.png](diversity.png) | [PDF](vector/diversity.pdf), [SVG](vector/diversity.svg) | PNG |
| Errors of generator and library | [verdicts.png](verdicts.png) | [PDF](vector/verdicts.pdf), [SVG](vector/verdicts.svg) | PNG |
| Error against solver calls | [curves.png](curves.png) | [PDF](vector/curves.pdf), [SVG](vector/curves.svg) | PNG |
| Five designs per method | [gallery.png](gallery.png) | PNG | PNG |
| Demo page | [demo.png](demo.png) | PNG | PNG |

Colours: orange is library and optimisation, green is foam and optimisation, blue is the generator, violet is the generator with discriminator. Heat flux and strain energy use
the same colour map, each cell scaled to its own 99.5 % quantile. Edges are smoothed for display.

The request of `opening` is one of 24 strut requests and was chosen by eye because its designs show well. All 16 designs of the generator had an error of at most 0.10. The best one
is shown with three that differ most from it and from each other, not the four most accurate ones. The connectivity and 3-pixel rules were used, and the best cell so far is shown after each solver call. Between solver calls the shapes and numbers are blended.

`architecture` shows one recorded step of design 7 of 16 for the same request, chosen because its change is easy to see. The cells, the inputs of the generator, its predicted change
and the final design are outputs of this run. The change of the optimiser is its first step from the same current cell. The maps have their own scales, and the sensitivities are drawn
with reversed sign, so that the same colour always means more solid. The coloured pixels of the updated cell differ from the current one.
