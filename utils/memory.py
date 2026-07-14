class Memory:

    def __init__(self):
        self.history = []

    def add(self, step, action, params, raw, think=None):
        self.history.append({
            "step": step,
            "action": action,
            "params": params,
            "raw": raw,
            "think": think or "",
        })

    def get_recent(self, k=3):
        return self.history[-k:]

    def reset(self):
        self.history = []