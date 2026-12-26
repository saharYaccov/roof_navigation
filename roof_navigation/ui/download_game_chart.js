async (plot) => {
    // Work on a fresh copy so exporting never alters the player's zoom or action filter.
    const figure = JSON.parse(plot.plot);
    const {layout} = figure;
    const game = layout.meta;
    if (!game) return;

    const events = figure.data.find(trace => trace.yaxis === "y2");
    figure.data = figure.data.filter(trace => trace !== events);
    for (const action of figure.data) {
        action.visible = true;
        action.showlegend = true;
        action.line.width = 3;
    }
    // Each event type in this game gets its own key in the slide's event legend.
    const labels = {
        "triangle-up": "עלייה בקומה", "triangle-down": "ירידה בקומה",
        x: "נפילה", diamond: "הגעה לגג", square: "מכסת צעדים"
    };
    for (const [symbol, name] of Object.entries(labels)) {
        const steps = events.x.filter((_, i) => events.marker.symbol[i] === symbol);
        if (!steps.length) continue;
        const index = events.marker.symbol.indexOf(symbol);
        figure.data.push({
            type: "scatter", mode: "markers", yaxis: "y2", name, legend: "legend2",
            x: steps, y: steps.map(() => 0.5), cliponaxis: false,
            marker: {symbol, size: 12, color: events.marker.color[index], line: {color: "white", width: 1}}
        });
    }

    const legend = {orientation: "h", x: 0.5, xanchor: "center", font: {size: 17}};
    Object.assign(layout, {
        title: {
            text: "בחירות הסוכן לאורך המשחק", x: 0.96, xanchor: "right", y: 0.96,
            font: {size: 30}, subtitle: {text: [game.building, game.model, game.outcome,
                game.steps + " צעדים"].join("   ·   "), font: {size: 19}}
        },
        margin: {l: 95, r: 48, t: 150, b: 130},
        font: {...layout.font, size: 18}, showlegend: true,
        legend: {...legend, y: -0.20, yanchor: "top"},
        legend2: {...legend, y: 1.04, yanchor: "bottom"}
    });
    layout.yaxis.title = {text: "שכיחות הבחירה בחלון של 20 צעדים"};
    const tickCount = Math.min(5, game.steps);
    layout.xaxis.tickmode = "array";
    layout.xaxis.tickvals = Array.from({length: tickCount}, (_, i) =>
        1 + Math.round(i * (game.steps - 1) / Math.max(1, tickCount - 1)));
    layout.annotations[0].font.size = 15;
    await window.Plotly.downloadImage(figure, {
        format: "png", width: 1200, height: 675, scale: 1.6, filename: game.filename
    });
}
