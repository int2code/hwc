"""Provide signals support for `WaveShare Modbus Poe ETH Relay` module.

Example configuration:

.. code-block:: python

    import time

    from hwc.common import Signals, DOSignal
    from hwc.waveshare import (
        SignalEnginWaveShareEthMb, SignalPropertiesWaveShareEthMb)


    class PowerBoard(Signals):
        dut_1_power = DOSignal(
            hardware_properties=[
                SignalPropertiesWaveShareEthMb(relay_no=1, active_state=True),
            ]
        )
        dut_2_power = DOSignal(
            hardware_properties=[
                SignalPropertiesWaveShareEthMb(relay_no=2, active_state=False),
            ]
        )


    engine = SignalEnginWaveShareEthMb('192.168.254.167')

    power_board = PowerBoard(engine)
    power_board.read_states()
    print(power_board.dut_1_power.state)
    print(power_board.dut_2_power.state)

    power_board.dut_1_power.state = True
    power_board.dut_2_power.state = False

    power_board.write_states()
    time.sleep(1)

    print(power_board.dut_1_power.state)
    print(power_board.dut_2_power.state)

    power_board.dut_1_power.state = False
    power_board.dut_2_power.state = True

    power_board.write_states()

    print(power_board.dut_1_power.state)
    print(power_board.dut_2_power.state)


"""

from dataclasses import dataclass
from typing import Literal

from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException, ModbusIOException
from pymodbus.framer.base import FramerType
from retry import retry

from ..common import Signal, SignalProperties, SignalsEngine


@dataclass
class SignalPropertiesWaveShareEthMb(SignalProperties):
    """Signal Properties specific for a `WaveShare Modbus Poe ETH Relay` module board."""

    relay_no: int
    active_state: Literal[True, False]


class SignalEnginWaveShareEthMb(SignalsEngine):
    """WaveShare Modbus POE ETH Relay driver.

    Optional bulk_relays is a one-based range of exclusively controlled outputs.
    For example, range(1, 13) writes relays 1 through 12 whenever any changes.
    Read the board first. Unchanged bank outputs are replayed from the cache,
    so no other controller may modify them. By default only changes are sent.

    https://www.waveshare.com/wiki/Modbus_POE_ETH_Relay_30CH

    """

    _SIGNAL_PROPERTY_TYPE = SignalPropertiesWaveShareEthMb

    def __init__(
        self,
        host_ip: str,
        port=4196,
        slave=1,
        number_of_relays: int = 30,
        *,
        bulk_relays: range = range(0),
    ) -> None:
        super().__init__()
        if bulk_relays.step != 1:
            raise ValueError("bulk_relays must be consecutive")
        self._bulk_relays = bulk_relays
        self._coils: dict[int, tuple[Signal, bool]] = {}
        self._slave = slave
        self._number_of_relays = number_of_relays
        self._modbus = ModbusTcpClient(
            host=host_ip,
            port=port,
            framer=FramerType.RTU,
        )

    def associate_signal_members(self, signal_members: list[Signal]) -> None:
        """Index physical coils once. Signal discovery order is alphabetical."""
        coils = {}
        for signal in signal_members:
            try:
                prop = signal.get_hw_property_by_type(self._SIGNAL_PROPERTY_TYPE)
            except ValueError:
                continue
            address = prop.relay_no - 1
            if not 0 <= address < self._number_of_relays or address in coils:
                raise ValueError(f"Invalid or duplicate relay number {prop.relay_no}")
            coils[address] = (signal, prop.active_state)
        if any(n - 1 not in coils for n in self._bulk_relays):
            raise ValueError("Every relay in bulk_relays must be mapped")
        self._coils = dict(sorted(coils.items()))
        super().associate_signal_members(signal_members)

    def _read_coils(self) -> list[bool]:
        response = self._modbus.read_coils(
            address=0, count=self._number_of_relays, device_id=self._slave
        )
        if response.isError() or len(response.bits) < self._number_of_relays:
            raise ModbusIOException(f"Invalid relay read: {response}")
        return response.bits

    def _update_signals_state(self, bits: list[bool]) -> None:
        for address, (signal, active) in self._coils.items():
            signal.__state__ = bits[address] == active

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def read_states(self) -> None:
        """Read all signal (relay) states from the board."""
        with self._modbus:
            bits = self._read_coils()
        self._update_signals_state(bits)

    def _pending_coils(self) -> dict[int, bool]:
        pending = {
            address: signal.__new_state__ == active
            for address, (signal, active) in self._coils.items()
            if signal.__state__ != signal.__new_state__
        }
        # Only bridge gaps within an explicitly owned, fully known relay bank.
        if any(n - 1 in pending for n in self._bulk_relays):
            for n in self._bulk_relays:
                signal, active = self._coils[n - 1]
                if signal.__new_state__ is None:
                    raise RuntimeError(
                        "Read relay states before writing a partial bank"
                    )
                pending[n - 1] = signal.__new_state__ == active
        return pending

    def _write_run(self, address: int, values: list[bool]) -> None:
        if len(values) == 1:
            response = self._modbus.write_coil(
                address=address, value=values[0], device_id=self._slave
            )
            valid = not response.isError() and response.bits == values
        else:
            response = self._modbus.write_coils(
                address=address, values=values, device_id=self._slave
            )
            valid = not response.isError() and response.count == len(values)
        if not valid or response.address != address:
            raise ModbusIOException(f"Invalid relay write acknowledgement: {response}")

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def write_states(self) -> None:
        """Write consecutive coils together and verify them in the same session."""
        pending = self._pending_coils()
        with self._modbus:
            for address in sorted(pending):
                if address - 1 in pending:
                    continue
                values = [pending[address]]
                while address + len(values) in pending:
                    values.append(pending[address + len(values)])
                self._write_run(address, values)
            bits = self._read_coils()
        # Assigning __state__ also clears the requested state. Preserve it on failure.
        for address, expected in pending.items():
            if bits[address] != expected:
                raise ModbusIOException(f"Readback mismatch on relay {address + 1}")
        self._update_signals_state(bits)
