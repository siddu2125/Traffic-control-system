import numpy as np
import traci


class TrafficEnvironment:

    def __init__(self, sumo_cmd, min_green=10, pressure_threshold=5):
        self.sumo_cmd = sumo_cmd
        self.traffic_lights = None
        self.min_green = min_green
        self.pressure_threshold = pressure_threshold
        self.phase_time = {}

    # --------------------------
    # START SIMULATION
    # --------------------------
    def start(self):
        traci.start(self.sumo_cmd)

        self.traffic_lights = traci.trafficlight.getIDList()
        print("Traffic Lights:", self.traffic_lights)  # 🔥 DEBUG

        if len(self.traffic_lights) == 0:
            raise ValueError("❌ No traffic lights found in SUMO network!")

        self.phase_time = {tls: 0 for tls in self.traffic_lights}

    # --------------------------
    # STEP
    # --------------------------
    # --------------------------
# STEP
# --------------------------
    def step(self):
        traci.simulationStep()

        for tls in self.traffic_lights:
            self.phase_time[tls] += 1

    # --------------------------
    # CLOSE
    # --------------------------
    def close(self):
        traci.close()

    # --------------------------
    # STATE (FIXED)
    # --------------------------
    def get_state(self):
        state = []

        for tls in self.traffic_lights:
            lanes = traci.trafficlight.getControlledLanes(tls)

            if len(lanes) == 0:
                continue

            queue = sum(traci.lane.getLastStepHaltingNumber(l) for l in lanes)
            wait = sum(traci.lane.getWaitingTime(l) for l in lanes)
            phase = traci.trafficlight.getPhase(tls)

            state.append([queue, wait, phase])

        if len(state) == 0:
            raise ValueError("❌ State is empty! Check lanes/traffic lights.")

        return np.array(state, dtype=np.float32)

    # --------------------------
    # PRESSURE
    # --------------------------
    def compute_pressure(self, tls):
        incoming = 0
        outgoing = 0

        lanes = traci.trafficlight.getControlledLanes(tls)

        for lane in lanes:
            incoming += traci.lane.getLastStepHaltingNumber(lane)

            for link in traci.lane.getLinks(lane):
                outgoing += traci.lane.getLastStepHaltingNumber(link[0])

        return incoming - outgoing

    # --------------------------
    # PRESSURE PHASE (SAFE)
    # --------------------------
    def pressure_phase(self, tls):
        current_phase = traci.trafficlight.getPhase(tls)

        if self.phase_time[tls] < self.min_green:
            return current_phase

        num_phases = len(traci.trafficlight.getCompleteRedYellowGreenDefinition(tls)[0].phases)
        best_phase = current_phase
        max_pressure = -1e9

        for phase in range(num_phases):
            pressure = self.compute_pressure(tls)

            if pressure > max_pressure:
                max_pressure = pressure
                best_phase = phase

        if best_phase != current_phase:
            self.phase_time[tls] = 0

        return best_phase

    # --------------------------
    # HYBRID CONTROL
    # --------------------------
    def apply_hybrid(self, rl_actions=None):
        for i, tls in enumerate(self.traffic_lights):

            base_phase = self.pressure_phase(tls)

            if rl_actions is not None:
                proposed = int(rl_actions[i])

                if self.phase_time[tls] >= self.min_green:
                    final_phase = proposed
                else:
                    final_phase = base_phase
            else:
                final_phase = base_phase

            traci.trafficlight.setPhase(tls, final_phase)

    # --------------------------
    # METRICS
    # --------------------------
    def get_metrics(self):
        total_queue = 0
        total_wait = 0

        for tls in self.traffic_lights:
            lanes = traci.trafficlight.getControlledLanes(tls)

            for lane in lanes:
                total_queue += traci.lane.getLastStepHaltingNumber(lane)
                total_wait += traci.lane.getWaitingTime(lane)

        return total_queue, total_wait

    # --------------------------
    # REWARD (OPTIONAL)
    # --------------------------
    def compute_reward(self):
        queue, wait = self.get_metrics()
        return -(queue + wait)