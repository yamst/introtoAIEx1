import plotly.subplots
import plotly.graph_objects as go

# 1. Your Data
maps = ["Map 12x12", "Map 15x15", "Map 20x20"]
algos = {
    "BFS-G": {"cost": [109, 121, 256], "expanded nodes": [141, 223, 390]},
    "GBFS": {"cost": [227, 188, 268], "expanded nodes": [33, 54, 46]},
    "A*": {"cost": [88, 106, 175], "expanded nodes": [90, 167, 309]},
    "A*-e0.5": {"cost": [89, 134, 204], "expanded nodes": [44, 127, 291]},
    "A*-e2": {"cost": [144, 126, 195], "expanded nodes": [38, 99, 197]},
    "A*-e4": {"cost": [125, 167, 268], "expanded nodes": [80, 135, 37]},

}
PLOT = "expanded nodes"
fig = go.Figure()
fig.update_layout(title_text=PLOT.upper() + " COMPARISON")
for name, data in algos.items():
    fig.add_trace(go.Bar(x=maps, y=data[PLOT], name=name))

fig.show()