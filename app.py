import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import yaml
from engine.solver import DrivetrainSimulator

st.set_page_config(page_title="OpenDriveSim — SUAS Propulsion Suite", layout="wide")
st.title("OpenDriveSim — Open-Source UAV Propulsion & Aero Suite")

# Ensure core directories exist
for folder in ["parks", "parts_db", "projects/suas_2027/configs"]:
    Path(folder).mkdir(parents=True, exist_ok=True)


def fetch_weather(lat: float, lon: float, date_str: str = "", hour: int = 12):
    try:
        if date_str.strip():
            url = (
                f"https://open-meteo.com{lat}&longitude={lon}"
                f"&start_date={date_str.strip()}&end_date={date_str.strip()}"
                f"&hourly=temperature_2m,surface_pressure,wind_speed_10m"
            )
            data = requests.get(url, timeout=6).json()["hourly"]
            return {
                "temp_c": round(data["temperature_2m"][hour], 1),
                "qnh_hpa": round(data["surface_pressure"][hour], 1),
                "wind_ms": round(data["wind_speed_10m"][hour] / 3.6, 2),
            }
        url = (
            f"https://open-meteo.com{lat}&longitude={lon}"
            f"&current=temperature_2m,surface_pressure,wind_speed_10m"
        )
        data = requests.get(url, timeout=6).json()["current"]
        return {
            "temp_c": round(data["temperature_2m"], 1),
            "qnh_hpa": round(data["surface_pressure"], 1),
            "wind_ms": round(data["wind_speed_10m"] / 3.6, 2),
        }
    except Exception as e:
        st.warning(f"Weather fetch unavailable ({e}). Using config values.")
        return None


# Sidebar Navigation
tab = st.sidebar.radio(
    "Navigation",
    ["1. Drive Simulator (Plane / X-Copter)", "2. Compare Configs (% Diff)", "3. Custom Park & Parts DB"],
)
project_name = st.sidebar.text_input("Project Folder", "suas_2027")
config_dir = Path(f"projects/{project_name}/configs")
config_dir.mkdir(parents=True, exist_ok=True)

# --- TAB 1: SIMULATOR ---
if tab == "1. Drive Simulator (Plane / X-Copter)":
    col_left, col_right = st.columns([1, 1.45])

    with col_left:
        st.subheader("Configuration & Environment")
        saved_configs = sorted([f.name for f in config_dir.glob("*.yaml")])
        selected_cfg = st.selectbox("Load Saved Config", saved_configs if saved_configs else ["<None>"])

        if selected_cfg != "<None>":
            raw_yaml = (config_dir / selected_cfg).read_text()
        else:
            raw_yaml = """name: New Setup
mode: plane
auw_g: 8500
num_motors: 2
env: {elevation_m: 150, temp_c: 22.0, qnh_hpa: 1013.25}
battery: {series: 12, parallel: 2, cell_mah: 10500, cell_v_nom: 3.45, cell_r_ohm: 0.002, max_discharge: 0.85}
esc: {cont_a: 200, max_a: 250, r_ohm: 0.0005}
motor: {kv: 190, i0_amp: 1.8, r_ohm: 0.0171, mass_g: 680}
prop: {diameter_in: 24, pitch_in: 10, blades: 2, p_const: 1.15, t_const: 1.0}
"""

        # Optional Park & Weather Override
        parks = sorted([p.stem for p in Path("parks").glob("*.yaml")])
        park_choice = st.selectbox("Flying Park Preset", ["Use Config Environment"] + parks)
        weather_override = None

        if park_choice != "Use Config Environment":
            park_info = yaml.safe_load(Path(f"parks/{park_choice}.yaml").read_text())
            st.caption(f"Elevation: {park_info['elevation_m']} m | Lat/Lon: {park_info['lat']}, {park_info['lon']}")
            if st.checkbox("Fetch Open-Meteo Weather"):
                w_date = st.text_input("Historical Date (YYYY-MM-DD, blank = live)", "")
                w_hour = st.slider("Hour of Day (0-23)", 0, 23, 12)
                weather_override = fetch_weather(park_info["lat"], park_info["lon"], w_date, w_hour)
                if weather_override:
                    weather_override["elevation_m"] = park_info["elevation_m"]
                    st.info(
                        f"Temp: {weather_override['temp_c']}°C | QNH: {weather_override['qnh_hpa']} hPa | "
                        f"Wind: {weather_override['wind_ms']} m/s"
                    )

        edited_yaml = st.text_area("YAML Config Editor", value=raw_yaml, height=310)
        save_filename = st.text_input("Save As Filename", selected_cfg if selected_cfg != "<None>" else "setup_v1.yaml")
        if st.button("Save Config"):
            (config_dir / save_filename).write_text(edited_yaml)
            st.success(f"Saved `{save_filename}` to `{config_dir}`")

    with col_right:
        st.subheader("Simulation Results")
        try:
            cfg = yaml.safe_load(edited_yaml)
            if weather_override:
                cfg["env"] = weather_override

            mode = st.radio("Flight Regime", ["Hover / Static (X-Copter)", "Forward Flight (Plane)"], horizontal=True)
            airspeed_mph = 0.0
            if mode == "Forward Flight (Plane)":
                airspeed_mph = st.slider("Airspeed (mph)", 10.0, 90.0, 60.0, 2.5)
            airspeed_ms = airspeed_mph * 0.44704

            sim = DrivetrainSimulator(cfg)
            sweep_df = pd.DataFrame(sim.run_throttle_sweep(airspeed_ms=airspeed_ms))

            # Highlight key metrics at 100% and 50% throttle
            full_row = sweep_df[sweep_df["Throttle (%)"] == 100].iloc[0]
            mid_row = sweep_df[sweep_df["Throttle (%)"] == 50].iloc[0]
            twr = full_row["Total Thrust (g)"] / cfg.get("auw_g", 1)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Max Thrust", f"{full_row['Total Thrust (g)']:.0f} g", f"TWR {twr:.2f}:1")
            m2.metric("Max Current", f"{full_row['Total Current (A)']:.1f} A", f"{full_row['Bus Voltage (V)']:.1f} V")
            m3.metric("50% Run Time", f"{mid_row['Run Time (min)']:.1f} min", f"{mid_row['Elec Power (W)']:.0f} W")
            m4.metric("50% Efficiency", f"{mid_row['Drive Efficiency (%)']:.1f}%", f"{mid_row['Spec. Thrust (g/W)']:.2f} g/W")

            st.dataframe(sweep_df, use_container_width=True, hide_index=True)

            chart_cols = st.multiselect(
                "Plot Curves vs. Throttle (%)",
                ["Total Thrust (g)", "Total Current (A)", "Drive Efficiency (%)", "Elec Power (W)", "Run Time (min)"],
                default=["Total Thrust (g)", "Total Current (A)"],
            )
            if chart_cols:
                fig = px.line(sweep_df, x="Throttle (%)", y=chart_cols, markers=True)
                st.plotly_chart(fig, use_container_width=True)

            d1, d2 = st.columns(2)
            d1.download_button("Export Table (CSV)", sweep_df.to_csv(index=False), file_name=f"{cfg['name']}_sweep.csv")
            d2.download_button("Export Config + Results (JSON)", json.dumps({"config": cfg, "results": sweep_df.to_dict("records")}, indent=2), file_name=f"{cfg['name']}.json")

        except Exception as e:
            st.error(f"Simulation Error: {e}")

# --- TAB 2: COMPARE CONFIGS ---
elif tab == "2. Compare Configs (% Diff)":
    st.subheader("Side-by-Side Config & Percent Difference")
    saved_configs = sorted([f.name for f in config_dir.glob("*.yaml")])

    if len(saved_configs) < 2:
        st.info("Save at least two `.yaml` configs in Tab 1 to compare them here.")
    else:
        c1, c2, c3 = st.columns([1, 1, 1])
        file_a = c1.selectbox("Baseline Config (A)", saved_configs, index=0)
        file_b = c2.selectbox("Candidate Config (B)", saved_configs, index=1)
        eval_throttle = c3.selectbox("Compare at Throttle (%)", [40, 50, 60, 70, 80, 90, 100], index=1)

        cfg_a = yaml.safe_load((config_dir / file_a).read_text())
        cfg_b = yaml.safe_load((config_dir / file_b).read_text())

        res_a = DrivetrainSimulator(cfg_a).solve_point(eval_throttle)
        res_b = DrivetrainSimulator(cfg_b).solve_point(eval_throttle)

        rows = []
        for k, val_a in res_a.items():
            if k == "Throttle (%)":
                continue
            val_b = res_b[k]
            pct = ((val_b - val_a) / val_a * 100.0) if val_a != 0 else 0.0
            rows.append({"Metric": k, file_a: val_a, file_b: val_b, "Delta": round(val_b - val_a, 2), "% Diff": f"{pct:+.2f}%"})

        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.download_button("Export Comparison (CSV)", comp_df.to_csv(index=False), file_name="config_comparison.csv")

# --- TAB 3: PARK & PARTS MAKER ---
elif tab == "3. Custom Park & Parts DB":
    p_col, db_col = st.columns(2)

    with p_col:
        st.subheader("Custom Park Maker")
        p_name = st.text_input("Park Name", "Sammamish Test Field")
        p_lat = st.number_input("Latitude", value=47.6163, format="%.4f")
        p_lon = st.number_input("Longitude", value=-122.0356, format="%.4f")
        p_elev = st.number_input("Elevation (m ASL)", value=150.0)
        if st.button("Save Park"):
            slug = p_name.lower().replace(" ", "_")
            Path(f"parks/{slug}.yaml").write_text(
                yaml.safe_dump({"name": p_name, "lat": p_lat, "lon": p_lon, "elevation_m": p_elev})
            )
            st.success(f"Saved `parks/{slug}.yaml`")

    with db_col:
        st.subheader("Custom Part Saver")
        part_type = st.selectbox("Component Type", ["motors", "batteries", "escs", "propellers"])
        part_name = st.text_input("Part Name", "Hobbywing XRotor C7225 190KV")
        part_specs = st.text_area("Specs (YAML format)", "kv: 190\ni0_amp: 1.8\nr_ohm: 0.0171\nmass_g: 680")
        if st.button("Save Part to Database"):
            db_file = Path(f"parts_db/{part_type}.yaml")
            existing = yaml.safe_load(db_file.read_text()) if db_file.exists() else {}
            existing[part_name] = yaml.safe_load(part_specs)
            db_file.write_text(yaml.safe_dump(existing))
            st.success(f"Added `{part_name}` to `parts_db/{part_type}.yaml`")
