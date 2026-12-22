# AircraftNMPC class
import casadi as ca
import numpy as np
from safe_rl.geometry import latlon_to_xy, hdg_to_psi, build_obstacles


class AircraftNMPC:
    """Nonlinear Model Predictive Controller for StaticObstacleEnv-v0."""

    def __init__(self, params, N: int = 15, dt_mpc: float = 8.0, max_polygons: int = 10, max_edges: int = 8):
        self.p = params
        self.N = N
        self.dt_mpc = dt_mpc
        self.M = max_polygons
        self.J_pad = max_edges
        self.fallback_count = 0
        self.last_ok = True
        self.last_status = ""
        self.last_error = ""
        self._build_solver()

    def _signed_distance_ca(self, q, nx_mat, ny_mat, px_mat, py_mat, b_vec, J_vec):
        s_list = []
        for m in range(self.M):
            nx = nx_mat[m, :]
            ny = ny_mat[m, :]
            px = px_mat[m, :]
            py = py_mat[m, :]
            b = b_vec[m, :]
            J_m = J_vec[m]

            d_out_sq = 1e12
            e_max = -1e12
            for j in range(self.J_pad):
                is_valid = j < J_m
                j_next = ca.if_else(j + 1 >= J_m, 0, j + 1)
                px_e = ca.vertcat(*[px[k] for k in range(self.J_pad)])[j_next]
                py_e = ca.vertcat(*[py[k] for k in range(self.J_pad)])[j_next]

                ex = px_e - px[j]
                ey = py_e - py[j]
                edge_len_sq = ca.fmax(ex * ex + ey * ey, 1e-12)
                t = ((q[0] - px[j]) * ex + (q[1] - py[j]) * ey) / edge_len_sq
                t_clamped = ca.fmin(1.0, ca.fmax(0.0, t))

                cx = px[j] + t_clamped * ex
                cy = py[j] + t_clamped * ey
                dist_sq = (q[0] - cx) ** 2 + (q[1] - cy) ** 2 + 1e-12
                d_out_sq = ca.if_else(is_valid, ca.fmin(d_out_sq, dist_sq), d_out_sq)

                h_edge = nx[j] * q[0] + ny[j] * q[1] - b[j]
                e_max = ca.if_else(is_valid, ca.fmax(e_max, h_edge), e_max)

            s_m = ca.if_else(e_max > 0, ca.sqrt(d_out_sq), e_max)
            s_list.append(s_m)
        return ca.vertcat(*s_list)

    def _obstacle_barrier_ca(self, q, nx_mat, ny_mat, px_mat, py_mat, b_vec, J_vec, kappa, r):
        s_m = self._signed_distance_ca(q, nx_mat, ny_mat, px_mat, py_mat, b_vec, J_vec)
        h_m = s_m - r
        z = -kappa * h_m
        z_max = ca.mmax(z)
        lse = z_max + ca.log(ca.sum1(ca.exp(z - z_max)))
        return -lse / kappa

    def _rk4_step(self, x, omega, v, dt):
        def f(st):
            return ca.vertcat(v * ca.cos(st[2]), v * ca.sin(st[2]), omega)

        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def _build_solver(self):
        opti = ca.Opti()
        X = opti.variable(3, self.N + 1)
        U = opti.variable(1, self.N)

        x0_p = opti.parameter(3)
        wpt_p = opti.parameter(2)
        v_p = opti.parameter(1)
        nx_p = opti.parameter(self.M, self.J_pad)
        ny_p = opti.parameter(self.M, self.J_pad)
        px_p = opti.parameter(self.M, self.J_pad)
        py_p = opti.parameter(self.M, self.J_pad)
        b_p = opti.parameter(self.M, self.J_pad)
        J_p = opti.parameter(self.M)

        opti.subject_to(X[:, 0] == x0_p)
        opti.subject_to(opti.bounded(-self.p.omega_max, U, self.p.omega_max))

        cost = 0
        margin = self.p.r + 1.5

        for k in range(self.N):
            x_next = self._rk4_step(X[:, k], U[0, k], v_p, self.dt_mpc)
            opti.subject_to(X[:, k + 1] == x_next)

            q_mid = 0.5 * (X[:2, k] + X[:2, k + 1])
            h_node = self._obstacle_barrier_ca(
                X[:2, k + 1], nx_p, ny_p, px_p, py_p, b_p, J_p, self.p.kappa, margin
            )
            h_mid = self._obstacle_barrier_ca(
                q_mid, nx_p, ny_p, px_p, py_p, b_p, J_p, self.p.kappa, margin
            )

            # Smooth C1 softplus-like penalty (avoids fmax kink during restoration)
            pen_node = ca.log1p(ca.exp(-ca.fmin(2.0 * h_node, 50.0))) / 2.0
            pen_mid = ca.log1p(ca.exp(-ca.fmin(2.0 * h_mid, 50.0))) / 2.0

            dx = X[0, k + 1] - wpt_p[0]
            dy = X[1, k + 1] - wpt_p[1]
            dist_huber = ca.sqrt(dx * dx + dy * dy + 1.0) - 1.0

            w_term = 8.0 if k == self.N - 1 else 1.0
            cost += w_term * dist_huber
            cost += 1.0 * (U[0, k] / self.p.omega_max) ** 2
            if k > 0:
                cost += 2.0 * ((U[0, k] - U[0, k - 1]) / self.p.omega_max) ** 2
            cost += 1.5e3 * (pen_node + pen_mid) + 3e3 * (pen_node ** 2 + pen_mid ** 2)

        goal_psi = ca.atan2(wpt_p[1] - X[1, self.N], wpt_p[0] - X[0, self.N])
        cost += 15.0 * (1.0 - ca.cos(X[2, self.N] - goal_psi))

        opti.minimize(cost)
        opts = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.max_iter": 80,
            "ipopt.max_wall_time": 1.0,
            "ipopt.tol": 2e-3,
            "ipopt.acceptable_tol": 3e-2,
            "ipopt.acceptable_iter": 5,
            "ipopt.mu_strategy": "adaptive",
        }
        opti.solver("ipopt", opts)

        self.opti = opti
        self.X, self.U = X, U
        self.x0_p, self.wpt_p, self.v_p = x0_p, wpt_p, v_p
        self.nx_p, self.ny_p, self.px_p, self.py_p = nx_p, ny_p, px_p, py_p
        self.b_p, self.J_p = b_p, J_p
        self._prev_U = np.zeros((1, self.N))

    def reset(self):
        self._prev_U = np.zeros((1, self.N))
        self.last_ok = True
        self.last_status = ""
        self.last_error = ""

    def act(self, env) -> np.ndarray:
        s = env.read_state()
        lat0, lon0 = s["lat"][0], s["lon"][0]
        psi = hdg_to_psi(s["hdg"][0])
        wpt_x, wpt_y = latlon_to_xy(s["wpt_lat"][0], s["wpt_lon"][0], lat0, lon0)
        N_arr, b_arr, J_arr = build_obstacles(s["polygons"], lat0, lon0)

        N_pad = np.zeros((self.M, self.J_pad, 4))
        b_pad = np.full((self.M, self.J_pad), 1000.0)
        J_pad = np.zeros(self.M)
        m_act = min(len(J_arr), self.M)
        j_act = min(N_arr.shape[1], self.J_pad)

        if m_act > 0 and j_act > 0:
            N_pad[:m_act, :j_act] = np.nan_to_num(
                N_arr[:m_act, :j_act], nan=0.0, posinf=0.0, neginf=0.0
            )
            b_pad[:m_act, :j_act] = np.nan_to_num(
                b_arr[:m_act, :j_act], nan=1000.0, posinf=1000.0, neginf=1000.0
            )
            J_pad[:m_act] = np.minimum(
                np.nan_to_num(J_arr[:m_act], nan=0.0, posinf=0.0, neginf=0.0),
                self.J_pad,
            )

        u_guess = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
        x_guess = np.zeros((3, self.N + 1))
        x_guess[:, 0] = [0.0, 0.0, psi]
        for k in range(self.N):
            om = u_guess[0, k]
            x_guess[0, k + 1] = x_guess[0, k] + env.v * np.cos(x_guess[2, k]) * self.dt_mpc
            x_guess[1, k + 1] = x_guess[1, k] + env.v * np.sin(x_guess[2, k]) * self.dt_mpc
            x_guess[2, k + 1] = x_guess[2, k] + om * self.dt_mpc

        x0_val = np.array([0.0, 0.0, psi], dtype=np.float64)
        wpt_val = np.array([wpt_x, wpt_y], dtype=np.float64)
        v_val = float(env.v)

        if not (
            np.all(np.isfinite(x0_val))
            and np.all(np.isfinite(wpt_val))
            and np.isfinite(v_val)
        ):
            raise ValueError(
                f"Non-finite NMPC inputs: x0={x0_val}, wpt={wpt_val}, v={v_val}"
            )

        if m_act > 0 and j_act > 0:
            N_pad[:m_act, :j_act] = np.nan_to_num(
                N_arr[:m_act, :j_act], nan=0.0, posinf=0.0, neginf=0.0
            )
            b_pad[:m_act, :j_act] = np.nan_to_num(
                b_arr[:m_act, :j_act], nan=1000.0, posinf=1000.0, neginf=1000.0
            )
            J_pad[:m_act] = np.minimum(
                np.nan_to_num(J_arr[:m_act], nan=0.0, posinf=0.0, neginf=0.0),
                self.J_pad,
            )

        self.opti.set_value(self.x0_p, x0_val)
        self.opti.set_value(self.wpt_p, wpt_val)
        self.opti.set_value(self.v_p, v_val)
        
        self.opti.set_value(self.nx_p, N_pad[:, :, 0])
        self.opti.set_value(self.ny_p, N_pad[:, :, 1])
        self.opti.set_value(self.px_p, N_pad[:, :, 2])
        self.opti.set_value(self.py_p, N_pad[:, :, 3])
        self.opti.set_value(self.b_p, b_pad)
        self.opti.set_value(self.J_p, J_pad)

        self.opti.set_initial(self.X, x_guess)
        self.opti.set_initial(self.U, u_guess)

        try:
            sol = self.opti.solve()
            u_opt = np.atleast_2d(sol.value(self.U))
            self._prev_U = u_opt
            self.last_ok = True
            self.last_error = ""
            self.last_status = self.opti.return_status() or "Solve_Succeeded"
            omega_cmd = float(u_opt[0, 0])
        except Exception as exc:
            self.fallback_count += 1
            self.last_ok = False
            self.last_error = f"{type(exc).__name__}: {exc}"
            try:
                status = self.opti.return_status()
            except Exception:
                status = ""
            self.last_status = status if status else self.last_error
            if self.fallback_count <= 3:
                print(f"[NMPC err #{self.fallback_count}] {self.last_error}")
            try:
                u_dbg = np.atleast_2d(self.opti.debug.value(self.U))
                omega_cmd = float(u_dbg[0, 0])
            except Exception:
                omega_cmd = float(self._prev_U[0, 0]) if np.size(self._prev_U) else 0.0

        a_norm = np.clip(omega_cmd / self.p.omega_max, -1.0, 1.0)
        return np.array([a_norm], dtype=np.float32)