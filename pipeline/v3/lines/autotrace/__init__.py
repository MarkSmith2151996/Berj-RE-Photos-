"""Autonomous wedge / striped-zone tracer with a numeric self-grade (RE-059).

Input: a region box in ground feet plus the shared photo inputs (original, camera map, class map, wire and
standing-object layers, lot mask, optional row dividers). No GPT or agent picks points; every mark comes from paint
found in the photo. `python -m pipeline.v3.lines.autotrace -h` for the command.

Modules: `paint` (two-edged strip detector on the full-size photo, one pass per colour), `shape` (top-down lines,
outline faces, evenly spaced stripes), `grade` (self-grade and the fix-and-repeat loop), `pictures` (review images),
`score` (comparison with a separately kept answer key; the tracer never reads a key).
"""
