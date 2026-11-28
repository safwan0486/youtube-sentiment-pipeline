"""Generate elastic/kibana_dashboard.ndjson (Kibana 8.13 Lens panels) from code.

    python elastic/build_dashboard.py
The setup container imports the file automatically.
"""
from __future__ import annotations

import json
from pathlib import Path

COMMENTS = "youtube-comments"
METRICS = "pipeline-metrics"


def count(label="Comments"):
    return {"label": label, "customLabel": True, "dataType": "number", "operationType": "count", "isBucketed": False,
            "scale": "ratio", "sourceField": "___records___", "params": {"emptyAsNull": True}}


def metric(op, field, label, fmt=None):
    col = {"label": label, "customLabel": True, "dataType": "number", "operationType": op,
           "isBucketed": False, "scale": "ratio", "sourceField": field, "params": {"emptyAsNull": True}}
    if fmt:
        col["params"]["format"] = fmt
    return col


def terms(field, label, size, order_col):
    return {"label": label, "customLabel": True, "dataType": "string", "operationType": "terms",
            "isBucketed": True, "scale": "ordinal", "sourceField": field,
            "params": {"size": size, "orderBy": {"type": "column", "columnId": order_col},
                       "orderDirection": "desc", "otherBucket": False, "missingBucket": False,
                       "parentFormat": {"id": "terms"}}}


def date_hist(field, label="Time"):
    return {"label": label, "customLabel": True, "dataType": "date", "operationType": "date_histogram",
            "isBucketed": True, "scale": "interval", "sourceField": field,
            "params": {"interval": "auto", "includeEmptyRows": True, "dropPartials": False}}


def lens(obj_id, title, vis_type, columns, order, visualization, index=COMMENTS):
    return {
        "type": "lens", "id": obj_id, "coreMigrationVersion": "8.8.0", "typeMigrationVersion": "8.9.0",
        "attributes": {
            "title": title, "description": "", "visualizationType": vis_type,
            "state": {
                "datasourceStates": {"formBased": {"layers": {"L1": {
                    "columns": columns, "columnOrder": order, "incompleteColumns": {}}}}},
                "visualization": visualization,
                "query": {"query": "", "language": "kuery"}, "filters": [],
                "internalReferences": [], "adHocDataViews": {},
            },
        },
        "references": [{"type": "index-pattern", "id": index, "name": "indexpattern-datasource-layer-L1"}],
    }


SENTIMENT_COLORS = {
    "assignments": [
        {"rule": {"type": "matchExactly", "values": [v]}, "color": {"type": "colorCode", "colorCode": c},
         "touched": True}
        for v, c in (("positive", "#2E9E6B"), ("neutral", "#A2A9B4"), ("negative", "#D6455D"))],
    "specialAssignments": [{"rule": {"type": "other"}, "color": {"type": "loop"}, "touched": False}],
    "paletteId": "eui_amsterdam_color_blind", "colorMode": {"type": "categorical"},
}


def metric_vis(acc):
    return {"layerId": "L1", "layerType": "data", "metricAccessor": acc}


def xy(series, x, ys, split=None, legend=True):
    layer = {"layerId": "L1", "layerType": "data", "seriesType": series, "xAccessor": x, "accessors": ys}
    if split:
        layer["splitAccessor"] = split
        layer["colorMapping"] = SENTIMENT_COLORS
    return {"legend": {"isVisible": legend, "position": "right"}, "valueLabels": "hide",
            "preferredSeriesType": series, "fittingFunction": "None", "layers": [layer]}


panels = [
    # (object, x, y, w, h)
    (lens("ytsent-total", "Comments analysed", "lnsMetric",
          {"m": count("Comments analysed")}, ["m"], metric_vis("m")), 0, 0, 12, 7),
    (lens("ytsent-videos", "Videos tracked", "lnsMetric",
          {"m": {**metric("unique_count", "video_id", "Videos tracked")}}, ["m"], metric_vis("m")), 12, 0, 12, 7),
    (lens("ytsent-latency", "Median end-to-end latency (ms)", "lnsMetric",
          {"m": metric("median", "e2e_latency_ms", "Median producer→Elasticsearch latency (ms)",
                     {"id": "number", "params": {"decimals": 0}})},
          ["m"], metric_vis("m")), 24, 0, 12, 7),
    (lens("ytsent-confidence", "Average model confidence", "lnsMetric",
          {"m": metric("average", "confidence", "Average model confidence",
                       {"id": "percent", "params": {"decimals": 1}})}, ["m"], metric_vis("m")), 36, 0, 12, 7),
    (lens("ytsent-donut", "Sentiment share", "lnsPie",
          {"s": terms("sentiment", "Sentiment", 3, "c"), "c": count()}, ["s", "c"],
          {"shape": "donut", "layers": [{"layerId": "L1", "layerType": "data", "primaryGroups": ["s"],
                                         "metrics": ["c"], "numberDisplay": "percent",
                                         "categoryDisplay": "default", "legendDisplay": "default",
                                         "nestedLegend": False,
                                         "colorMapping": SENTIMENT_COLORS}]}), 0, 7, 16, 14),
    (lens("ytsent-timeline", "Real-time sentiment timeline", "lnsXY",
          {"t": date_hist("indexed_at"), "s": terms("sentiment", "Sentiment", 3, "c"), "c": count()},
          ["t", "s", "c"], xy("bar_stacked", "t", ["c"], "s")), 16, 7, 32, 14),
    (lens("ytsent-by-video", "Sentiment by video", "lnsXY",
          {"v": terms("video_title", "Video", 10, "c"), "s": terms("sentiment", "Sentiment", 3, "c"), "c": count()},
          ["v", "s", "c"], xy("bar_horizontal_percentage_stacked", "v", ["c"], "s")), 0, 21, 24, 16),
    (lens("ytsent-throughput", "Spark throughput (rows/sec per micro-batch)", "lnsXY",
          {"t": date_hist("timestamp"),
           "r": metric("max", "processed_rows_per_sec", "Processed rows/sec"),
           "i": metric("max", "input_rows_per_sec", "Input rows/sec")},
          ["t", "r", "i"], xy("line", "t", ["r", "i"]), index=METRICS), 24, 21, 24, 16),
    (lens("ytsent-top-comments", "Most-liked comments", "lnsDatatable",
          {"txt": terms("text.keyword", "Comment", 15, "likes"),
           "sent": {**terms("sentiment", "Sentiment", 1, "likes")},
           "likes": metric("max", "comment_likes", "Likes")},
          ["txt", "sent", "likes"],
          {"layerId": "L1", "layerType": "data",
           "columns": [{"columnId": "txt"}, {"columnId": "sent"}, {"columnId": "likes"}]}), 0, 37, 48, 16),
]

panels_json, refs, objects = [], [], []
for i, (obj, x, y, w, h) in enumerate(panels, 1):
    objects.append(obj)
    pid = f"p{i}"
    panels_json.append({"type": "lens", "gridData": {"x": x, "y": y, "w": w, "h": h, "i": pid},
                        "panelIndex": pid, "embeddableConfig": {"enhancements": {},
                                             **({"hidePanelTitles": True} if obj["attributes"]["visualizationType"] == "lnsMetric" else {})}, "panelRefName": f"panel_{pid}"})
    refs.append({"type": "lens", "id": obj["id"], "name": f"{pid}:panel_{pid}"})

dashboard = {
    "type": "dashboard", "id": "ytsent-dashboard", "coreMigrationVersion": "8.8.0",
    "typeMigrationVersion": "8.9.0",
    "attributes": {
        "title": "YouTube Comment Sentiment (real-time)",
        "description": "Kafka → Spark Structured Streaming → Elasticsearch",
        "timeRestore": True, "timeFrom": "now-1h", "timeTo": "now",
        "refreshInterval": {"pause": False, "value": 10000},
        "panelsJSON": json.dumps(panels_json),
        "optionsJSON": json.dumps({"useMargins": True, "syncColors": True, "syncCursor": True,
                                   "syncTooltips": False, "hidePanelTitles": False}),
        "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(
            {"query": {"query": "", "language": "kuery"}, "filter": []})},
    },
    "references": refs,
}

out = Path(__file__).with_name("kibana_dashboard.ndjson")
out.write_text("\n".join(json.dumps(o) for o in objects + [dashboard]) + "\n", encoding="utf-8")
print(f"wrote {len(objects)} visualisations + dashboard -> {out}")
