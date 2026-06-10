import plotly.subplots
import plotly.graph_objects as go

# 1. Your Data
maps = ["Map 12x12", "Map 15x15", "Map 20x20"]
algos = {
    "BFS-G": {"cost": [109, 121, 256], "expanded nodes": [141, 223, 390]},
    "GBFS": {"cost": [227, 188, 268], "expanded nodes": [32, 53, 45]},
    "A*": {"cost": [87, 106, 175], "expanded nodes": [90, 166, 308]},
    "A*-e0.5": {"cost": [87, 115, 176], "expanded nodes": [97, 162, 588]},
    "A*-e2": {"cost": [91, 106, 176], "expanded nodes": [39, 341, 3209]},
    "A*-e4": {"cost": [109, 144, 280], "expanded nodes": [25, 57, 54]},

}
PLOT = "cost"
fig = go.Figure()
fig.update_layout(title_text=PLOT.upper() + " COMPARISON")
for name, data in algos.items():
    fig.add_trace(go.Bar(x=maps, y=data[PLOT], name=name))
    if PLOT == "expanded nodes":
        # cut off values above 1000 for better visualization
        fig.update_yaxes(range=[0, 750])

fig.show()