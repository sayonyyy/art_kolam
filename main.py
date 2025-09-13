# main.py
from kolam_analysis import analyze_kolam
from kolam_generator import generate_kolam
from kolam_draw import draw_kolam

# Example: analyze an existing Kolam
dots_example = [(10,10),(30,10),(10,30),(30,30)]
paths_example = [[(10,10),(30,10),(30,30),(10,30),(10,10)],
                 [(10,10),(30,30)]]
shape_example = (40,40)

analysis = analyze_kolam(dots_example, paths_example, shape_example)
print("Kolam Analysis:")
print(analysis)

# Generate new Kolam based on analysis
dots_gen, paths_gen = generate_kolam(
    grid_size=analysis['grid_size'],
    shape=shape_example,
    motifs=analysis['motifs'],
    symmetry=analysis['symmetry']
)

# Draw the generated Kolam
draw_kolam(dots_gen, paths_gen)
