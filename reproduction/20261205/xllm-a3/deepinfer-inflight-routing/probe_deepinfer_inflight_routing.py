"""Exercise the real DeepInfer adapter's admission and publication on CPU."""

import argparse
from collections import deque
import importlib.util
from pathlib import Path
from threading import Event
from types import SimpleNamespace


class Ticket:
    def __init__(self, number):
        self.identifier = number
        self.token_ids = [123, number]
        self.max_tokens = 4
        self.ignore_eos = True
        self.min_tokens = 4
        self.cancelled = Event()
        self.publications = []

    def publish(self, tokens, reason):
        self.publications.append((list(tokens), reason))

    def fail(self, error):
        pass


class Service:
    def __init__(self):
        self.tickets = [Ticket(i) for i in range(19)]
        self.queue = deque(self.tickets[:16])

    def next_request(self, timeout=0):
        return self.queue.popleft() if self.queue else None

    def close(self):
        pass


class Collectives:
    def __init__(self):
        self.commands = []
        self.other_publications = []

    def get_rank(self, group):
        return 0

    def get_world_size(self, group):
        return 4

    def get_global_rank(self, group, rank):
        return rank

    def broadcast_object_list(self, command, **kwargs):
        pass

    def scatter_object_list(self, local, commands, **kwargs):
        self.commands.append(commands)
        local[0] = commands[0]

    def gather_object(self, events, object_gather_list, **kwargs):
        object_gather_list[:] = [events, self.other_publications, [], []]


class Engine:
    def __init__(self, service, collectives, stopping):
        self.service = service
        self.collectives = collectives
        self.stopping = stopping

    def _add_request(self, prompt, options, *, prompt_token_ids):
        assert prompt is None
        assert options == dict(temperature=0, max_tokens=4, ignore_eos=True, first_n_token_no_eos=4)
        return SimpleNamespace(request_id=prompt_token_ids[1])

    def iter_output_batches(self, before_step):
        before_step()
        self.collectives.other_publications = [(1, 932, "length", None), (3, 934, "length", None)]
        yield []
        self.collectives.other_publications = []
        self.service.tickets[2].cancelled.set()
        self.service.queue.extend(self.service.tickets[16:])
        before_step()
        owner = next(rank for rank, (arrivals, _) in enumerate(self.collectives.commands[-1])
                     if any(arrival[0] == 16 for arrival in arrivals))
        events = [SimpleNamespace(request_id=16, token_id=935, finished=True, finish_reason="length")]
        if owner:
            self.collectives.other_publications = [(16, 935, "length", None)]
            events = []
        self.stopping.set()
        yield events


def assignments(commands):
    return {arrival[0]: rank for rank, (arrivals, _) in enumerate(commands) for arrival in arrivals}


def exercise(drive, route):
    service = Service()
    collectives = Collectives()
    stopping = Event()
    drive(Engine(service, collectives, stopping), collectives, None, lambda **kwargs: kwargs,
          service, stopping, route_by_inflight=route)
    initial, second = collectives.commands
    assert assignments(initial) == {i: i % 4 for i in range(16)}
    assert second[2][1] == [2]
    assert service.tickets[1].publications == [([932], "length")]
    assert service.tickets[3].publications == [([934], "length")]
    assert service.tickets[16].publications == [([935], "length")]
    assert all(len(arrival) == 5 and arrival[1] == [123, arrival[0]]
               for arrivals, _ in second for arrival in arrivals)
    return assignments(second)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("deepinfer_candidate_adapter", args.candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert exercise(module.drive, False) == {16: 0, 17: 1, 18: 2}
    assert exercise(module.drive, True) == {16: 1, 17: 2, 18: 3}


if __name__ == "__main__":
    main()
