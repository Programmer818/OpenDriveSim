import numpy as np
from scipy.optimize import root_scalar


class DrivetrainSimulator:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        env = cfg.get("env", {})
        self.temp_c = env.get("temp_c", 25.0)
        temp_k = self.temp_c + 273.15
        qnh_pa = env.get("qnh_hpa", 1013.25) * 100.0
        elev_m = env.get("elevation_m", 0.0)
        p_local = qnh_pa * (1.0 - 2.25577e-5 * elev_m) ** 5.25588
        self.rho = p_local / (287.058 * temp_k)

    def prop_aero(self, rpm: float, airspeed_ms: float = 0.0):
        prop = self.cfg["prop"]
        D = prop["diameter_in"] * 0.0254
        pitch = prop["pitch_in"] * 0.0254
        blades = prop.get("blades", 2)
        n = rpm / 60.0
        if n <= 0.1:
            return 0.0, 0.0

        pitch_ratio = pitch / D
        J = airspeed_ms / (n * D)
        J_zero_thrust = pitch_ratio * 1.15

        # Scale static coefficients by pitch-to-diameter ratio and blade count
        blade_factor = (blades / 2.0) ** 0.85
        ct_static = (0.086 + 0.031 * pitch_ratio) * blade_factor * prop.get("t_const", 1.0)
        cp_static = (0.019 + 0.035 * pitch_ratio) * blade_factor * prop.get("p_const", 1.06)

        ct = max(0.0, ct_static * (1.0 - (J / J_zero_thrust) ** 1.5))
        cp = max(0.005, cp_static * (1.0 - 0.6 * (J / J_zero_thrust) ** 2))

        thrust_n = ct * self.rho * (n ** 2) * (D ** 4)
        power_w = cp * self.rho * (n ** 3) * (D ** 5)
        torque_nm = power_w / (2.0 * np.pi * n)
        return thrust_n, torque_nm

    def _effective_motor_r(self, i_m: float, v_bus: float, u: float):
        mot = self.cfg["motor"]
        r_20 = mot["r_ohm"]
        if not mot.get("thermal_model", True):
            return r_20, self.temp_c

        # Thermal resistance (°C/W) scaled by motor mass (default calibrated to 755g class)
        r_th = mot.get("r_th_c_per_w", 0.095 * (755.0 / max(100.0, mot.get("mass_g", 755.0))))
        i0_ref = mot["i0_amp"]
        v_ref = mot.get("i0_v_ref", 10.0)
        v_eff = max(0.0, u * v_bus)
        i0 = i0_ref * ((v_eff / v_ref) ** 0.5) if v_eff > 0 else 0.0

        r_m = r_20
        t_mot = self.temp_c
        for _ in range(15):
            p_copper = (i_m ** 2) * r_m
            p_iron = v_eff * min(i_m, i0)
            t_mot = min(350.0, self.temp_c + (p_copper + p_iron) * r_th)
            r_next = r_20 * (1.0 + 0.00393 * (t_mot - 20.0))
            if abs(r_next - r_m) < 1e-6:
                r_m = r_next
                break
            r_m = 0.5 * r_m + 0.5 * r_next
        return r_m, t_mot

    def solve_point(self, throttle_pct: float, airspeed_ms: float = 0.0):
        u = float(np.clip(throttle_pct / 100.0, 0.01, 1.0))
        bat = self.cfg["battery"]
        mot = self.cfg["motor"]
        esc = self.cfg["esc"]
        n_mot = self.cfg.get("num_motors", 1)

        v_ocv = bat["series"] * bat["cell_v_nom"]
        r_bat_total = (bat["series"] / bat["parallel"]) * bat["cell_r_ohm"]
        i0_ref = mot["i0_amp"]
        v_ref = mot.get("i0_v_ref", 10.0)

        def eval_electrical(rpm):
            back_emf = rpm / mot["kv"]
            r_m = mot["r_ohm"]
            for _ in range(8):
                # Buck-converter equivalent circuit: I_dc = u * I_phase
                r_eff = r_m + esc["r_ohm"] + (u ** 2) * n_mot * r_bat_total
                i_m = max(0.0, (u * v_ocv - back_emf) / r_eff)
                i_dc_m = u * i_m
                v_bus = v_ocv - (i_dc_m * n_mot) * r_bat_total
                r_m, t_mot = self._effective_motor_r(i_m, v_bus, u)

            v_eff = max(0.0, u * v_bus)
            i0 = i0_ref * ((v_eff / v_ref) ** 0.5) if v_eff > 0 else 0.0
            q_motor = (30.0 / (np.pi * mot["kv"])) * max(0.0, i_m - i0)
            return i_m, i_dc_m, v_bus, r_m, t_mot, q_motor

        def torque_residual(rpm):
            _, _, _, _, _, q_motor = eval_electrical(rpm)
            _, q_prop = self.prop_aero(rpm, airspeed_ms)
            return q_motor - q_prop

        max_rpm = max(100.0, v_ocv * mot["kv"])
        sol = root_scalar(torque_residual, bracket=[10.0, max_rpm], method="brentq")
        rpm = sol.root

        i_m, i_dc_m, v_bus, r_m, t_mot, _ = eval_electrical(rpm)
        # Account for ~1.5% ESC PWM switching loss at partial throttle
        esc_loss_factor = 1.0 + 0.015 * (1.0 - u)
        i_total = i_dc_m * n_mot * esc_loss_factor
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
            "Motor Current (A)": round(i_dc_m, 2),
            "Total Current (A)": round(i_total, 2),
            "Bus Voltage (V)": round(v_bus, 2),
            "Elec Power (W)": round(p_elec, 1),
            "Total Thrust (g)": round(thrust_total_g, 1),
            "Spec. Thrust (g/W)": round(spec_thrust, 2),
            "Drive Efficiency (%)": round(eff_pct, 1),
            "Motor Temp (C)": round(t_mot, 1),
            "Run Time (min)": round(run_time_min, 1),
        }

    def run_throttle_sweep(self, airspeed_ms: float = 0.0):
        throttles = [20, 30, 40, 50, 60, 70, 80, 90, 100]
        return [self.solve_point(t, airspeed_ms) for t in throttles]
