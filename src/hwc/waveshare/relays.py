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
from typing import Dict, Iterator, List, Literal, Tuple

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
    """Signals engine implementation for WaveShare Modbus Poe ETH Relay.

    By default, only changed relays are written, one at a time.
    Set write_all_relays=True to write the entire board in one request.
    In that mode, call read_states() before changing a subset of relays.
    Cached values can overwrite changes made by another controller.

    More information: https://www.waveshare.com/wiki/Modbus_POE_ETH_Relay

    """

    _SIGNAL_PROPERTY_TYPE = SignalPropertiesWaveShareEthMb

    def __init__(
        self,
        host_ip: str,
        port=4196,
        slave=1,
        number_of_relays: int = 30,
        *,
        write_all_relays: bool = False,
    ) -> None:
        super().__init__()
        self._slave = slave
        self._number_of_relays = number_of_relays
        self._write_all_relays = write_all_relays
        self._last_read: List[bool] = []
        self._modbus = ModbusTcpClient(
            host=host_ip,
            port=port,
            framer=FramerType.RTU,
        )

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def read_states(self) -> None:
        """Read all signal (relay) states from the board."""
        with self._modbus:
            current_status = self._read_relays_states()
        self._update_signals_state(current_status, self._signal_members)

    def _read_relays_states(self) -> List[bool]:
        relays_state = self._modbus.read_coils(
            address=0, count=self._number_of_relays, device_id=self._slave
        )
        if isinstance(relays_state, ModbusIOException):
            raise relays_state
        if len(relays_state.bits) < self._number_of_relays:
            raise ModbusIOException(
                f"Invalid response received from modbus: {relays_state}"
            )

        if self._write_all_relays:
            return relays_state.bits[: self._number_of_relays]
        return relays_state.bits

    def _get_relays_to_update(self) -> Iterator[Tuple[int, bool]]:
        signals_to_update = [
            i for i in self._signal_members if not i.__state__ == i.__new_state__
        ]
        for signal in signals_to_update:
            try:
                relay_no = signal.get_hw_property_by_type(
                    self._SIGNAL_PROPERTY_TYPE
                ).relay_no
            except ValueError:
                continue
            active_state = signal.get_hw_property_by_type(
                self._SIGNAL_PROPERTY_TYPE
            ).active_state
            new_state = (
                signal.__new_state__ if active_state else not signal.__new_state__
            )
            yield relay_no - 1, new_state

    def _set_all_relays_states(self, relays_to_change: Dict[int, bool]) -> None:
        if not self._last_read and len(relays_to_change) != self._number_of_relays:
            raise RuntimeError("The board state is unknown. Please call first read_states() so that "
                               "all the relays are initialized with proper values.")

        relay_states = self._last_read.copy() or [False] * self._number_of_relays
        for address, new_state in relays_to_change.items():
            if not 0 <= address < self._number_of_relays:
                raise ValueError(f"Invalid relay number: {address + 1}")
            relay_states[address] = new_state

        with self._modbus:
            response = self._modbus.write_coils(
                address=0, values=relay_states, device_id=self._slave
            )
            if (
                response.isError()
                or response.address != 0
                or response.count != len(relay_states)
            ):
                raise ModbusIOException(f"Invalid relay write response: {response}")
            current_status = self._read_relays_states()

        # Updating the signals clears their requested states, so verify first.
        if current_status != relay_states:
            raise ModbusIOException("Relay states after update do not match the requested values")
        self._update_signals_state(current_status, self._signal_members)

    def _update_signals_state(
        self, current_status: List[bool], signals: List["Signal"]
    ) -> None:
        if self._write_all_relays:
            self._last_read = current_status
        for signal in signals:
            try:
                relay_no = signal.get_hw_property_by_type(
                    self._SIGNAL_PROPERTY_TYPE
                ).relay_no
            except ValueError:
                continue
            active_state = signal.get_hw_property_by_type(
                self._SIGNAL_PROPERTY_TYPE
            ).active_state

            state = current_status[relay_no - 1]
            state = state if active_state else not state
            signal.__state__ = state

    @retry(exceptions=ModbusException, tries=3, delay=1, jitter=(0.05, 0.25))
    def write_states(self) -> None:
        """Write pending changes and refresh the relay states."""
        changes = self._get_relays_to_update()
        if self._write_all_relays:
            relays_to_change = dict(changes)
            if relays_to_change:
                self._set_all_relays_states(relays_to_change)
                return
        else:
            for address, new_state in changes:
                with self._modbus:
                    self._modbus.write_coil(
                        address=address, value=new_state, device_id=self._slave
                    )
        self.read_states()
