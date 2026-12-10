import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import unicodedata
import zipfile

import pandas as pd
import polyline
import requests

GTFS_URL = "https://opendata.vlci.valencia.es/dataset/ab058cf8-ad3e-4d9c-ac89-0c6367ecf351/resource/c81b69e6-c082-44dc-acc6-66fc417b4e66/download/google_transit.zip"
OUTPUT_DIR = "data"
HASH_FILE = "gtfs_sha256.txt"


def get_hash(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def time_to_minutes(time_str: str) -> int:
  """Convierte 'HH:MM:SS' a minutos del día operativo (soporta >= 24h)."""
  if pd.isna(time_str):
    return -1
  parts = str(time_str).strip().split(":")
  if len(parts) >= 2:
    return int(parts[0]) * 60 + int(parts[1])
  return -1


def clean_text(val: str) -> str:
  """Normaliza texto Unicode (elimina \xa0 y espacios redundantes)."""
  if pd.isna(val):
    return ""
  normalized = unicodedata.normalize("NFKC", str(val))
  return " ".join(normalized.split())


def line_sort_key(line: str):
  """Orden natural de líneas: 4, 10, 99, C1, N1..."""
  m = re.match(r"^([A-Za-z]*)(\d+)([A-Za-z]*)$", line.strip())
  if m:
    prefix, num, suffix = m.groups()
    return (0 if not prefix else 1, prefix, int(num), suffix)
  return (2, line, 0, "")


def parse_direction_id(val) -> int | None:
  if pd.isna(val):
    return None
  raw = str(val).strip()
  if not raw:
    return None
  try:
    return int(float(raw))
  except ValueError:
    return None


def build_routes_emt(
    trips: pd.DataFrame,
    stop_times_full: pd.DataFrame,
    stop_name_map: dict[str, str],
) -> dict:
  """
  Extrae el recorrido ordenado de paradas (incluyendo la última parada/cabecera)
  para cada línea y sentido/variante, filtrando viajes cortos de cocheras.
  """
  print("Extrayendo recorridos por línea en routes_emt.json...")

  ordered_st = stop_times_full.dropna(subset=["trip_id", "stop_id"]).copy()
  ordered_st["stop_id"] = ordered_st["stop_id"].astype(str).str.strip()
  ordered_st = ordered_st[ordered_st["stop_id"] != ""]

  if "stop_sequence" in ordered_st.columns:
    ordered_st = ordered_st.sort_values(
        by=["trip_id", "stop_sequence"], kind="mergesort"
    )

  # Secuencia ordenada completa de stop_ids por trip_id
  trip_sequences = (
      ordered_st.groupby("trip_id", sort=False)["stop_id"]
      .apply(tuple)
      .to_dict()
  )

  has_dir = "direction_id" in trips.columns
  valid_trips = trips.dropna(subset=["line", "trip_id"]).copy()
  valid_trips["seq"] = valid_trips["trip_id"].map(trip_sequences)
  valid_trips = valid_trips[
      valid_trips["seq"].map(lambda s: bool(s) and len(s) >= 2)
  ]

  routes_out = {}
  for line_raw, line_group in valid_trips.groupby("line"):
    line_str = str(line_raw).strip()
    if not line_str or line_str.lower() == "nan":
      continue

    candidates_by_headsign = {}
    for _, row in line_group.iterrows():
      seq = row["seq"]
      headsign = clean_text(row.get("trip_headsign", ""))
      if not headsign:
        end_name = stop_name_map.get(seq[-1], seq[-1])
        headsign = end_name

      dir_val = parse_direction_id(row["direction_id"]) if has_dir else None
      shape_id = (
          "" if pd.isna(row.get("shape_id")) else str(row["shape_id"]).strip()
      )

      bucket = candidates_by_headsign.setdefault(headsign, {})
      if seq not in bucket:
        bucket[seq] = {
            "count": 0,
            "shapes": {},
            "dirs": {},
        }
      entry = bucket[seq]
      entry["count"] += 1
      if shape_id:
        entry["shapes"][shape_id] = entry["shapes"].get(shape_id, 0) + 1
      if dir_val is not None:
        entry["dirs"][dir_val] = entry["dirs"].get(dir_val, 0) + 1

    line_variants = []
    for headsign, seq_map in candidates_by_headsign.items():
      max_len = max(len(seq) for seq in seq_map.keys())
      # Descarta viajes cortos (salidas/entradas a cocheras < 85% del recorrido completo)
      full_seqs = [
          (seq, info)
          for seq, info in seq_map.items()
          if len(seq) >= max_len * 0.85
      ]
      best_seq, best_info = max(
          full_seqs,
          key=lambda item: (item[1]["count"], len(item[0])),
      )

      best_shape = (
          max(best_info["shapes"].items(), key=lambda x: x[1])[0]
          if best_info["shapes"]
          else None
      )
      best_dir = (
          max(best_info["dirs"].items(), key=lambda x: x[1])[0]
          if best_info["dirs"]
          else None
      )

      variant = {
          "headsign": headsign,
          "stops": list(best_seq),
          "_trips": best_info["count"],
      }
      if best_shape:
        variant["shape_id"] = best_shape
      if best_dir is not None:
        variant["dir"] = best_dir

      line_variants.append(variant)

    # Ordena primero por direction_id (0=Ida, 1=Vuelta) y luego por frecuencia descendente
    line_variants.sort(
        key=lambda v: (
            v.get("dir", 99),
            -v.pop("_trips", 0),
            v["headsign"],
        )
    )
    if line_variants:
      routes_out[line_str] = line_variants

  return dict(sorted(routes_out.items(), key=lambda kv: line_sort_key(kv[0])))


def main():
  print("Descargando GTFS de EMT Valencia...")
  headers = {"User-Agent": "Mozilla/5.0 (EMT GTFS Sync Agent)"}
  resp = requests.get(GTFS_URL, headers=headers, timeout=60)
  resp.raise_for_status()
  raw_zip = resp.content
  current_hash = get_hash(raw_zip)

  # 1. Control de cambios por hash SHA256
  is_manual_run = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"

  if is_manual_run:
    print("Ejecución manual (workflow_dispatch): omitiendo caché SHA256.")
  elif os.path.exists(HASH_FILE):
    with open(HASH_FILE, "r", encoding="utf-8") as f:
      last_hash = f.read().strip()
    if current_hash == last_hash:
      print("El feed es idéntico al último procesado. Deteniendo ejecución.")
      sys.exit(0)

  print("Actualización detectada. Purgando directorio anterior...")
  if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

  os.makedirs(f"{OUTPUT_DIR}/departures", exist_ok=True)

  zf = zipfile.ZipFile(io.BytesIO(raw_zip))

  # 2. Carga con las cabeceras exactas del feed
  routes = pd.read_csv(
      zf.open("routes.txt"), dtype={"route_id": str, "route_short_name": str}
  )
  trips = pd.read_csv(
      zf.open("trips.txt"),
      dtype={
          "route_id": str,
          "service_id": str,
          "trip_id": str,
          "trip_headsign": str,
          "shape_id": str,
          "direction_id": str,
      },
  )
  stops = pd.read_csv(zf.open("stops.txt"), dtype={"stop_id": str})
  stop_times = pd.read_csv(
      zf.open("stop_times.txt"), dtype={"trip_id": str, "stop_id": str}
  )

  calendar = (
      pd.read_csv(zf.open("calendar.txt"), dtype={"service_id": str})
      if "calendar.txt" in zf.namelist()
      else pd.DataFrame()
  )
  calendar_dates = (
      pd.read_csv(
          zf.open("calendar_dates.txt"), dtype={"service_id": str, "date": str}
      )
      if "calendar_dates.txt" in zf.namelist()
      else pd.DataFrame()
  )

  # Mapeo route_id -> route_short_name (Línea: "4", "C1", etc.)
  route_map = dict(zip(routes["route_id"], routes["route_short_name"]))
  trips["line"] = trips["route_id"].map(route_map)
  trips["trip_headsign"] = trips["trip_headsign"].fillna("").apply(clean_text)

  if "stop_sequence" in stop_times.columns:
    stop_times["stop_sequence"] = pd.to_numeric(
        stop_times["stop_sequence"], errors="coerce"
    )

  stop_name_map = {
      str(row["stop_id"]).strip(): clean_text(row["stop_name"])
      for _, row in stops.iterrows()
  }

  # -------------------------------------------------------------
  # routes_emt.json (USA stop_times completo, sin recortar la última parada)
  # Se guarda suelto fuera del .gz de salidas
  # -------------------------------------------------------------
  routes_emt = build_routes_emt(
      trips=trips,
      stop_times_full=stop_times,
      stop_name_map=stop_name_map,
  )
  with open(f"{OUTPUT_DIR}/routes_emt.json", "w", encoding="utf-8") as f:
    json.dump(routes_emt, f, ensure_ascii=False, separators=(",", ":"))

  # -------------------------------------------------------------
  # FILTRO CLAVE: Aislar únicamente las SALIDAS comerciales
  # -------------------------------------------------------------
  print(
      "Filtrando salidas reales (excluyendo llegadas/términos de trayecto)..."
  )

  # Criterio A: Descartar la última parada de cada viaje (llegada a fin de línea)
  if "stop_sequence" in stop_times.columns:
    max_seq_per_trip = stop_times.groupby("trip_id")["stop_sequence"].transform(
        "max"
    )
    is_departure = stop_times["stop_sequence"] < max_seq_per_trip
  else:
    is_departure = stop_times.groupby("trip_id").cumcount(ascending=False) > 0

  # Criterio B: Descartar paradas técnicas o de solo descenso (pickup_type == 1)
  if "pickup_type" in stop_times.columns:
    is_pickup_allowed = (
        ~stop_times["pickup_type"]
        .astype(str)
        .str.strip()
        .isin(["1", "1.0"])
    )
    is_departure = is_departure & is_pickup_allowed

  departures_stop_times = stop_times[is_departure].copy()

  # 3. stops.json (líneas que realmente parten de cada parada)
  print("Procesando paradas y líneas vinculadas...")
  trip_stops = departures_stop_times[["trip_id", "stop_id"]].drop_duplicates()
  trip_lines = trip_stops.merge(trips[["trip_id", "line"]], on="trip_id")
  lines_per_stop = (
      trip_lines.dropna(subset=["line"])
      .groupby("stop_id")["line"]
      .unique()
      .apply(lambda x: sorted(list(set(str(l) for l in x))))
      .to_dict()
  )

  stops_list = []
  for _, row in stops.iterrows():
    sid = str(row["stop_id"]).strip()
    stops_list.append({
        "id": sid,
        "name": clean_text(row["stop_name"]),
        "lat": round(float(row["stop_lat"]), 5),
        "lon": round(float(row["stop_lon"]), 5),
        "lines": lines_per_stop.get(sid, []),
    })

  with open(f"{OUTPUT_DIR}/stops.json", "w", encoding="utf-8") as f:
    json.dump(stops_list, f, ensure_ascii=False, separators=(",", ":"))

  # 4. shapes.json consolidado
  if "shapes.txt" in zf.namelist():
    print("Codificando trazados en shapes.json...")
    shapes_df = pd.read_csv(zf.open("shapes.txt"), dtype={"shape_id": str})
    shapes_df.sort_values(by=["shape_id", "shape_pt_sequence"], inplace=True)

    encoded_shapes = {}
    for shape_id, group in shapes_df.groupby("shape_id"):
      coords = list(zip(group["shape_pt_lat"], group["shape_pt_lon"]))
      encoded_shapes[shape_id] = polyline.encode(coords)

    trip_shapes = (
        trips.dropna(subset=["shape_id", "line"])[
            ["line", "shape_id", "trip_headsign"]
        ]
        .drop_duplicates(subset=["shape_id"])
    )

    all_shapes = {}
    for line, group in trip_shapes.groupby("line"):
      line_str = str(line)
      all_shapes[line_str] = {}
      for _, r in group.iterrows():
        shp_id = r["shape_id"]
        if shp_id in encoded_shapes:
          all_shapes[line_str][shp_id] = {
              "headsign": r["trip_headsign"],
              "poly": encoded_shapes[shp_id],
          }

    with open(f"{OUTPUT_DIR}/shapes.json", "w", encoding="utf-8") as f:
      json.dump(all_shapes, f, ensure_ascii=False, separators=(",", ":"))

  # 5. Calendarios: Días de semana (1=Lunes .. 7=Domingo) y excepciones
  print("Mapeando vigencia y días de servicio...")
  service_info = {}
  day_cols = [
      "monday",
      "tuesday",
      "wednesday",
      "thursday",
      "friday",
      "saturday",
      "sunday",
  ]

  if not calendar.empty:
    for _, row in calendar.iterrows():
      active_days = [
          idx + 1 for idx, day in enumerate(day_cols) if int(row[day]) == 1
      ]
      service_info[str(row["service_id"])] = {
          "days": active_days,
          "dates": [],
      }

  if not calendar_dates.empty:
    for _, row in calendar_dates.iterrows():
      sid = str(row["service_id"])
      d_str = str(row["date"])
      ex_type = int(row["exception_type"])

      if sid not in service_info:
        service_info[sid] = {"days": [], "dates": []}

      if ex_type == 1:
        service_info[sid]["dates"].append(d_str)

  # 6. Salidas por parada: departures/{stop_id}.json + consolidado all
  print("Generando salidas programadas por parada y consolidado...")
  departures_stop_times["m"] = departures_stop_times["departure_time"].apply(
      time_to_minutes
  )
  valid_times = departures_stop_times[departures_stop_times["m"] >= 0]

  merged_trips = valid_times.merge(
      trips[["trip_id", "service_id", "trip_headsign", "line"]], on="trip_id"
  )

  all_departures = {}

  for stop_id, group in merged_trips.groupby("stop_id"):
    sid_str = str(stop_id)
    schedules = []
    service_groups = group.groupby(["line", "trip_headsign", "service_id"])

    for (line, headsign, s_id), rows in service_groups:
      srv = service_info.get(s_id, {"days": [], "dates": []})
      mins = sorted(list(set(rows["m"].tolist())))

      entry = {
          "line": str(line),
          "dest": headsign,
          "days": srv["days"],
          "times": mins,
      }
      if srv["dates"]:
        entry["dates"] = srv["dates"]

      schedules.append(entry)

    stop_payload = {"id": sid_str, "schedules": schedules}
    all_departures[sid_str] = stop_payload

    with open(
        f"{OUTPUT_DIR}/departures/{sid_str}.json", "w", encoding="utf-8"
    ) as f:
      json.dump(stop_payload, f, ensure_ascii=False, separators=(",", ":"))

  all_json_bytes = json.dumps(
      all_departures, ensure_ascii=False, separators=(",", ":")
  ).encode("utf-8")

  with open(f"{OUTPUT_DIR}/departures_all.json", "wb") as f:
    f.write(all_json_bytes)

  with gzip.open(
      f"{OUTPUT_DIR}/departures_all.json.gz", "wb", compresslevel=6
  ) as f:
    f.write(all_json_bytes)

  # 7. Guardar hash de la versión procesada
  with open(HASH_FILE, "w", encoding="utf-8") as f:
    f.write(current_hash)

  print("Procesamiento completado con éxito.")


if __name__ == "__main__":
  main()