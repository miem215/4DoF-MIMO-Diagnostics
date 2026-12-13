import casadi as ca
import numpy as np
from Kinematic import KinematicsEngine

class NMPCController:
    def __init__(self, dt=0.02, horizon=20, u_max=30.0, dq_max=6.0):
        self.dt = dt
        self.N = horizon
        self.u_max = u_max
        self.dq_max = dq_max
        self.kin = KinematicsEngine()
        
        # Define the permanent optimization problem graph ONCE
        self.opti = ca.Opti()
        
        # Decision variables over the horizon (pure rigid body states)
        self.X = self.opti.variable(8, self.N + 1)
        self.U = self.opti.variable(4, self.N)
        
        # Declare explicit PARAMETERS that change every time step
        self.p_q_curr = self.opti.parameter(4)
        self.p_dq_curr = self.opti.parameter(4)
        self.p_target_pos = self.opti.parameter(3)
        self.p_kstiff_est = self.opti.parameter(4)
        self.p_q_ref = self.opti.parameter(4)
        self.p_u_prev = self.opti.parameter(4)
        
        # Warm-start buffers
        self._prev_X = None
        self._prev_U = None
        self._u_prev = np.zeros(4)
        
        self._build_optimization_graph()

    def _build_optimization_graph(self):
        cost = 0
        
        self.opti.subject_to(self.X[:, 0] == ca.vertcat(self.p_q_curr, self.p_dq_curr))
        stiffness_ratio = ca.fmax(self.p_kstiff_est / 50000.0, 0.05)
        
        for k in range(self.N):
            ee_pos = self.kin.forward_kinematics_sym(self.X[:4, k])
            
            # 1. Cartesian Tracking Cost
            cost += ca.sumsqr(ee_pos - self.p_target_pos) * 500.0
            
            # 2. Posture Tracking Cost
            cost += ca.sumsqr(self.X[:4, k] - self.p_q_ref) * 10.0
            
            # 3. Safe Cost-Scaling, Velocity Damping, and Control-Rate (Jerk) Smoothing
            cost += ca.sumsqr(self.U[:, k] / stiffness_ratio) * 0.2
            cost += ca.sumsqr(self.X[4:, k]) * 0.2
            u_prev_k = self.p_u_prev if k == 0 else self.U[:, k - 1]
            cost += ca.sumsqr(self.U[:, k] - u_prev_k) * 0.1
            
            # 4. Exact Zero-Order-Hold Rigid-Body Integration
            q_next = self.X[:4, k] + self.X[4:, k] * self.dt + 0.5 * self.U[:, k] * (self.dt ** 2)
            dq_next = self.X[4:, k] + self.U[:, k] * self.dt
            
            self.opti.subject_to(self.X[:, k+1] == ca.vertcat(q_next, dq_next))
            # Bound k+1 (covers terminal state N and avoids conflicting with noisy X[:, 0])
            self.opti.subject_to(self.opti.bounded(-3.14, self.X[:4, k+1], 3.14))
            self.opti.subject_to(self.opti.bounded(-self.dq_max, self.X[4:, k+1], self.dq_max))
            self.opti.subject_to(self.opti.bounded(-self.u_max, self.U[:, k], self.u_max))
            
        ee_final_pos = self.kin.forward_kinematics_sym(self.X[:4, self.N])
        cost += ca.sumsqr(ee_final_pos - self.p_target_pos) * 1000.0
        cost += ca.sumsqr(self.X[:4, self.N] - self.p_q_ref) * 20.0
        cost += ca.sumsqr(self.X[4:, self.N]) * 1.0
        
        self.opti.minimize(cost)
        opts = {
            'expand': True,
            'ipopt.print_level': 0,
            'ipopt.sb': 'yes',
            'print_time': 0,
            'ipopt.max_iter': 50,
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.warm_start_bound_push': 1e-6,
            'ipopt.warm_start_mult_bound_push': 1e-6,
            'ipopt.mu_init': 1e-4,
        }
        self.opti.solver('ipopt', opts)

    def solve(self, q_curr, dq_curr, target_pos, kstiff_est, M_inv=None, q_ref=None):
        if q_ref is None:
            q_ref = np.zeros(4)
        self.opti.set_value(self.p_q_curr, q_curr)
        self.opti.set_value(self.p_dq_curr, dq_curr)
        self.opti.set_value(self.p_target_pos, target_pos)
        self.opti.set_value(self.p_kstiff_est, kstiff_est)
        self.opti.set_value(self.p_q_ref, q_ref)
        self.opti.set_value(self.p_u_prev, self._u_prev)
        
        # Shifted warm-start from previous trajectory
        if self._prev_X is not None and self._prev_U is not None:
            X_init = np.hstack([self._prev_X[:, 1:], self._prev_X[:, -1:]])
            X_init[:, 0] = np.concatenate([q_curr, dq_curr])
            U_init = np.hstack([self._prev_U[:, 1:], self._prev_U[:, -1:]])
            self.opti.set_initial(self.X, X_init)
            self.opti.set_initial(self.U, U_init)
        else:
            x0 = np.concatenate([q_curr, dq_curr])
            self.opti.set_initial(self.X, np.tile(x0[:, None], (1, self.N + 1)))
            self.opti.set_initial(self.U, np.zeros((4, self.N)))
        
        try:
            sol = self.opti.solve()
            self._prev_X = sol.value(self.X)
            self._prev_U = sol.value(self.U)
            u0 = self._prev_U[:, 0].copy()
            self._u_prev = u0
            return u0
        except Exception:
            self._prev_X = None
            self._prev_U = None
            q_error = q_ref - q_curr
            dq_error = -dq_curr
            fallback_u = np.clip(20.0 * q_error + 5.0 * dq_error, -self.u_max, self.u_max)
            self._u_prev = fallback_u
            return fallback_u