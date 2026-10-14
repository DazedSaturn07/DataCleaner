"""Table adapters for structured JSON and XES event logs."""

import gzip
import json
import xml.etree.ElementTree as ET

import pandas as pd


def json_table(path, lines=False, max_rows=None):
    with path.open(encoding="utf-8-sig") as stream:
        if lines:
            records = []
            for line in stream:
                if line.strip():
                    if max_rows is not None and len(records) >= max_rows:
                        break
                    records.append(json.loads(line))
        else:
            data = json.load(stream)
            if isinstance(data, dict):
                containers = [
                    key
                    for key in ("data", "records", "rows")
                    if isinstance(data.get(key), list)
                ]
                records = data[containers[0]] if len(containers) == 1 else [data]
            else:
                records = data
            if not isinstance(records, list):
                raise ValueError(
                    "JSON must contain records, a record object, or a data/records/rows array"
                )
            if max_rows is not None:
                records = records[:max_rows]
    if records and not all(isinstance(row, dict) for row in records):
        raise ValueError("Each JSON record must be an object")

    # Encode arrays as JSON instead of multiplying the table's row count.
    def flatten(record, prefix=""):
        flat = {}
        for key, value in record.items():
            name = prefix + str(key)
            if isinstance(value, dict):
                child = flatten(value, name + ".")
                if set(flat) & set(child):
                    raise ValueError("JSON contains colliding flattened keys")
                flat.update(child)
            else:
                if name in flat:
                    raise ValueError("JSON contains colliding flattened keys")
                flat[name] = (
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, list)
                    else value
                )
        return flat

    return pd.DataFrame([flatten(row) for row in records])


def xes_table(path, max_rows=None):
    """One row per event; case attributes and ordering remain explicit."""
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    # XES does not require DTDs. Reject them before ElementTree can expand entities.
    with opener(path, "rb") as stream:
        tail = b""
        while chunk := stream.read(65536):
            probe = tail + chunk
            if b"<!DOCTYPE" in probe.upper() or b"<!ENTITY" in probe.upper():
                raise ValueError("XES DTD/entity declarations are not supported")
            tail = probe[-16:]

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    def attributes(element):
        result = {}
        for child in element:
            key = child.get("key")
            if key is None:
                continue
            if key in result:
                raise ValueError(f"Duplicate XES attribute: {key}")
            if len(child):
                # Preserve nested attributes as structured text.
                result[key] = ET.tostring(child, encoding="unicode")
            else:
                result[key] = child.get("value")
        return result

    rows = []
    trace_index = 0
    defaults = {"trace": {}, "event": {}}
    with opener(path, "rb") as stream:
        for _, element in ET.iterparse(stream, events=("end",)):
            if local(element.tag) == "global" and element.get("scope") in defaults:
                defaults[element.get("scope")] = attributes(element)
            if local(element.tag) != "trace":
                continue
            case = {
                "case:" + key: value
                for key, value in {**defaults["trace"], **attributes(element)}.items()
            }
            events = [child for child in element if local(child.tag) == "event"]
            for event_index, event in enumerate(events):
                if max_rows is not None and len(rows) >= max_rows:
                    return pd.DataFrame(rows)
                row = {
                    "xes_trace_index": trace_index,
                    "xes_event_index": event_index,
                    **case,
                }
                values = {**defaults["event"], **attributes(event)}
                if set(row) & set(values):
                    raise ValueError(
                        "XES event attributes collide with case/order columns"
                    )
                rows.append({**row, **values})
            trace_index += 1
            element.clear()
    return pd.DataFrame(rows)
