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

    By default, write only changed relays and read back the board using
    the same connection. Partial updates work without an initial read.

    Set write_all_relays=True to send one multi-coil request per update.
    Use this only with exclusive control of the board. Unchanged relays,
    including unmapped ones, are copied from the last read. Call read_states()
    before the first partial update in this mode.

    https://www.waveshare.com/wiki/Modbus_POE_ETH_Relay_30CH

    """

    _SIGNAL_PROPERTY_TYPE = SignalPropertiesWaveShareEthMb

    def __init__(  # pylint: disable=too-many-arguments
        self,
        host_ip: str,
        port=4196,
        slave=1,
        number_of_relays: int = 30,
        *,
        write_all_relays: bool = False,
    ) -> None:
        super().__init__()
        self._write_all_relays = write_all_relays
        self._last_read: list[bool] | None = None
        self._relays: list[tuple[Signal, SignalPropertiesWaveShareEthMb]] = []
        self._slave = slave
        self._number_of_relays = number_of_relays
        self._modbus = ModbusTcpClient(
            host=host_ip,
            port=port,
            framer=FramerType.RTU,
        )

    def associate_signal_members(self, signal_members: list[Signal]) -> None:
        """Resolve hardware properties once, ignoring signals for other engines."""
        relays = []
        relay_numbers = set()
        for signal in signal_members:
            try:
                prop = signal.get_hw_property_by_type(self._SIGNAL_PROPERTY_TYPE)
            except ValueError:
                continue
            if not 1 <= prop.relay_no <= self._number_of_relays:
                raise ValueError(f"Invalid relay number {prop.relay_no}")
            if self._write_all_relays and prop.relay_no in relay_numbers:
                raise ValueError(f"Duplicate relay number {prop.relay_no}")
            relay_numbers.add(prop.relay_no)
            relays.append((signal, prop))

        self._relays = relays
        self._last_read = None
        super().associate_signal_members(signal_members)

    def _read_coils(self) -> list[bool]:
        response = self._modbus.read_coils(
            address=0, count=self._number_of_relays, device_id=self._slave
        )
        if response.isError() or len(response.bits) < self._number_of_relays:
            raise ModbusIOException(f"Invalid relay read: {response}")
        return response.bits[: self._number_of_relays]

    def _update_signals_state(self, bits: list[bool]) -> None:
        self._last_read = bits
        for signal, prop in self._relays:
            signal.__state__ = bits[prop.relay_no - 1] == prop.active_state

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def read_states(self) -> None:
        """Read all signal (relay) states from the board."""
        with self._modbus:
            bits = self._read_coils()
        self._update_signals_state(bits)

    def _pending_coils(self) -> dict[int, bool]:
        """Convert requested logical changes to zero-based physical coil values."""
        changes = {}
        for signal, prop in self._relays:
            if signal.__new_state__ != signal.__state__:
                changes[prop.relay_no - 1] = signal.__new_state__ == prop.active_state
        return changes

    def _board_values(self, changes: dict[int, bool]) -> list[bool]:
        if self._last_read is None:
            if len(changes) != self._number_of_relays:
                raise RuntimeError("Call read_states() before a partial update")
            return [changes[address] for address in range(self._number_of_relays)]

        values = self._last_read.copy()
        for address, value in changes.items():
            values[address] = value
        return values

    def _write_board(self, values: list[bool]) -> None:
        response = self._modbus.write_coils(
            address=0, values=values, device_id=self._slave
        )
        if response.isError() or response.address != 0 or response.count != len(values):
            raise ModbusIOException(f"Invalid board write acknowledgement: {response}")

    def _write_changes(self, changes: dict[int, bool]) -> None:
        for address, value in changes.items():
            response = self._modbus.write_coil(
                address=address, value=value, device_id=self._slave
            )
            if (
                response.isError()
                or response.address != address
                or response.bits != [value]
            ):
                raise ModbusIOException(
                    f"Invalid coil write acknowledgement: {response}"
                )

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def write_states(self) -> None:
        """Write pending outputs and refresh all signals, even after a no-op."""
        changes = self._pending_coils()
        board = (
            self._board_values(changes) if changes and self._write_all_relays else None
        )
        with self._modbus:
            if board is not None:
                self._write_board(board)
            else:
                self._write_changes(changes)
            bits = self._read_coils()

        # Assigning signal.__state__ also clears its pending request.
        expected = enumerate(board) if board is not None else changes.items()
        for address, value in expected:
            if bits[address] != value:
                raise ModbusIOException(
                    f"Relay {address + 1}: expected {value}, got {bits[address]}"
                )
        self._update_signals_state(bits)
