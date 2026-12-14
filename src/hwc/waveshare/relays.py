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

    Every change writes all physical relays. Use one controller per board.
    Read the board before a partial update to initialize unchanged outputs,
    including any relays without a mapped signal.

    https://www.waveshare.com/wiki/Modbus_POE_ETH_Relay_30CH

    """

    _SIGNAL_PROPERTY_TYPE = SignalPropertiesWaveShareEthMb

    def __init__(
        self,
        host_ip: str,
        port=4196,
        slave=1,
        number_of_relays: int = 30,
    ) -> None:
        super().__init__()
        self._last_read: list[bool] = []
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
        self._coils = coils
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
        for address, (signal, active) in self._coils.items():
            signal.__state__ = bits[address] == active

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def read_states(self) -> None:
        """Read all signal (relay) states from the board."""
        with self._modbus:
            bits = self._read_coils()
        self._update_signals_state(bits)

    def _pending_states(self) -> list[bool] | None:
        if all(s.__state__ == s.__new_state__ for s, _ in self._coils.values()):
            return None

        # A full initial assignment (e.g. bench reset) needs no prior read.
        if not self._last_read and len(self._coils) != self._number_of_relays:
            raise RuntimeError("Read the board before updating unmapped relays")
        values = self._last_read.copy() or [False] * self._number_of_relays
        for address, (signal, active) in self._coils.items():
            if signal.__new_state__ is None:
                raise RuntimeError("Read the board before a partial update")
            values[address] = signal.__new_state__ == active
        return values

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def write_states(self) -> None:
        """Write one complete board if changed, then refresh all states."""
        values = self._pending_states()
        with self._modbus:
            if values is not None:
                response = self._modbus.write_coils(
                    address=0, values=values, device_id=self._slave
                )
                if (
                    response.isError()
                    or response.address != 0
                    or response.count != self._number_of_relays
                ):
                    raise ModbusIOException(
                        f"Invalid relay write acknowledgement: {response}"
                    )
            bits = self._read_coils()

        # Updating the signals clears pending changes, so verify first.
        if values is not None and bits != values:
            raise ModbusIOException(
                f"Relay readback mismatch: expected {values}, got {bits}"
            )
        self._update_signals_state(bits)
