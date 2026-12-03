import numpy as np
from scipy.optimize import root_scalar


class DrivetrainSimulator:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        # Calculate air density (kg/m^3) from elevation, temp, and QNH pressure
        env = cfg.get("env", {})
        temp_k = env.get("temp_c", 25.0) + 273.15
        qnh_pa = env.get("qnh_hpa", 1013.25) * 100.0
        elev_m = env.get("elevation_m", 0.0)
        p_local = qnh_pa * (1.0 - 2.25577e-5 * elev_m) ** 5.25588
        self.rho = p_local / (287.058 * temp_k)

    def prop_aero(self, rpm: float, airspeed_ms: float):
        prop = self.cfg["prop"]
        D = prop["diameter_in"] * 0.0254
        pitch = prop["pitch_in"] * 0.0254
        n = rpm / 60.0
        if n <= 0.1:
            return 0.0, 0.0

        J = airspeed_ms / (n * D)
        J_zero_thrust = (pitch / D) * 1.15

        ct_static = 0.095 * prop.get("t_const", 1.0)
        cp_static = 0.042 * prop.get("p_const", 1.15)

        ct = max(0.0, ct_static * (1.0 - (J / J_zero_thrust) ** 1.5))
        cp = max(0.005, cp_static * (1.0 - 0.6 * (J / J_zero_thrust) ** 2))

        thrust_n = ct * self.rho * (n ** 2) * (D ** 4)
        power_w = cp * self.rho * (n ** 3) * (D ** 5)
        torque_nm = power_w / (2.0 * np.pi * n)
        return thrust_n, torque_nm

    def solve_point(self, throttle_pct: float, airspeed_ms: float = 0.0):
        u = np.clip(throttle_pct / 100.0, 0.01, 1.0)
        bat = self.cfg["battery"]
        mot = self.cfg["motor"]
        esc = self.cfg["esc"]
        n_mot = self.cfg.get("num_motors", 1)

        v_ocv = bat["series"] * bat["cell_v_nom"]
        r_bat_total = (bat["series"] / bat["parallel"]) * bat["cell_r_ohm"]

        def torque_residual(rpm):
            back_emf = rpm / mot["kv"]
            r_eff = mot["r_ohm"] + esc["r_ohm"] + u * n_mot * r_bat_total
            i_m = max(0.0, (u * v_ocv - back_emf) / r_eff)
            q_motor = (30.0 / (np.pi * mot["kv"])) * max(0.0, i_m - mot["i0_amp"])
            _, q_prop = self.prop_aero(rpm, airspeed_ms)
            return q_motor - q_prop

        max_rpm = max(100.0, v_ocv * mot["kv"])
        sol = root_scalar(torque_residual, bracket=[10.0, max_rpm], method="brentq")
        rpm = sol.root

        back_emf = rpm / mot["kv"]
        r_eff = mot["r_ohm"] + esc["r_ohm"] + u * n_mot * r_bat_total
        i_m = max(0.0, (u * v_ocv - back_emf) / r_eff)
        i_total = i_m * n_mot
        v_bus = v_ocv - i_total * r_bat_total

        p_elec = v_bus * i_total
        thrust_n, q_prop = self.prop_aero(rpm, airspeed_ms)
        thrust_total_g = (thrust_n * n_mot / 9.80665) * 1000.0
        p_mech = q_prop * (2.0 * np.pi * (rpm / 60.0)) * n_mot
        eff_pct = (p_mech / p_elec * 100.0) if p_elec > 0 else 0.0

        usable_wh = v_ocv * (bat["parallel"] * bat["cell_mah"] / 1000.0) * bat["max_discharge"]
        run_time_min = (usable_wh / p_elec * 60.0) if p_elec > 0 else 0.0
        spec_thrust = (thrust_total_g / p_elec) if p_elec > 0 else 0.0

        return {
            "Throttle (%)": round(throttle_pct, 1),
            "RPM": round(rpm, 0),
            "Motor Current (A)": round(i_m, 2),
            "Total Current (A)": round(i_total, 2),
            "Bus Voltage (V)": round(v_bus, 2),
            "Elec Power (W)": round(p_elec, 1),
            "Total Thrust (g)": round(thrust_total_g, 1),
            "Spec. Thrust (g/W)": round(spec_thrust, 2),
            "Drive Efficiency (%)": round(eff_pct, 1),
            "Run Time (min)": round(run_time_min, 1),
        }

    def run_throttle_sweep(self, airspeed_ms: float = 0.0):
        throttles = [20, 30, 40, 50, 60, 70, 80, 90, 100]
        return [self.solve_point(t, airspeed_ms) for t in throttles]
