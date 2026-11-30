import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass


class QueueFull(Exception):
    pass


class QueueExpired(Exception):
    pass


@dataclass(eq=False, slots=True)
class Ticket:
    ready: asyncio.Future[None]
    batch: bool
    queued_at: float
    admitted: bool = False


class Admission:
    """Owns a slot until the upstream response ends or the client disconnects."""

    def __init__(
        self,
        mode: str,
        slots: int,
        queue_size: int,
        wait: float,
        batch_age: float,
        pressure_batch_slots: int,
    ):
        self.mode = mode
        self.slots = slots
        self.queue_size = queue_size
        self.wait = wait
        self.batch_age = batch_age
        self.pressure_batch_slots = pressure_batch_slots
        self.queue: deque[Ticket] = deque()
        self.active = 0
        self.active_batch = 0
        self.pressure = False
        self.started = self.rejected = self.expired = 0

    def set_pressure(self, pressure: bool) -> None:
        self.pressure = pressure
        if self.queue:
            self._dispatch()

    def _dispatch(self) -> None:
        if self.mode == "adaptive" and self.pressure:
            batch_limit = self.pressure_batch_slots
        else:
            batch_limit = self.slots

        while self.queue and self.active < self.slots:
            if self.mode == "fixed":
                ticket = self.queue[0]
            else:
                batch = None
                if self.active_batch < batch_limit:
                    batch = next((item for item in self.queue if item.batch), None)
                interactive = next((item for item in self.queue if not item.batch), None)
                now = asyncio.get_running_loop().time()
                if batch and now - batch.queued_at >= self.batch_age:
                    ticket = batch
                else:
                    ticket = interactive or batch

                if ticket is None:
                    return

            self.queue.remove(ticket)
            ticket.admitted = True
            self.active += 1
            self.active_batch += int(ticket.batch)
            self.started += 1
            ticket.ready.set_result(None)

    @asynccontextmanager
    async def slot(self, batch: bool):
        loop = asyncio.get_running_loop()
        ticket = Ticket(loop.create_future(), batch, loop.time())
        self.queue.append(ticket)
        self._dispatch()

        if not ticket.admitted and len(self.queue) > self.queue_size:
            self.queue.remove(ticket)
            self.rejected += 1
            raise QueueFull

        try:
            try:
                async with asyncio.timeout(self.wait):
                    await asyncio.shield(ticket.ready)
            except TimeoutError as exc:
                self.expired += 1
                raise QueueExpired from exc
            yield
        finally:
            if ticket.admitted:
                self.active -= 1
                self.active_batch -= int(ticket.batch)
            else:
                self.queue.remove(ticket)
            self._dispatch()

    def stats(self) -> dict:
        return {
            "mode": self.mode,
            "active": self.active,
            "active_batch": self.active_batch,
            "queued": len(self.queue),
            "started": self.started,
            "rejected": self.rejected,
            "expired": self.expired,
            "memory_pressure": self.pressure,
        }
