"""
RECORD ACCELEROMETER MEASUREMENTS FOR ACCELEROMETER CALIBRATION assisted by AI

Forked From: Michael Wrona

This code reads acceleroemter measurements in G's over a serial connection 
and logs them to a tab-delimited text file. It also pauses between each 
reading and averages a few measurements.
"""

import os
import sys
import math
import pandas
import serial

MAX_MEAS = 200  
AVG_MEAS = 4
SER_PORT = '/dev/ttyACM0'
SER_BAUD = 115200
ACCEL_FILENAME = os.path.join(os.getcwd(), 'acceldata.txt')
MAGNO_FILENAME = os.path.join(os.getcwd(), 'magnodata.txt')
DELIM    = ' '

class SerialPort:
    """Create and read data from a serial port.

    Attributes:
        read(**kwargs): Read and decode data string from serial port.
    """

    def __init__(self, port, baud=9600):
        """Create and read serial data.

        Args:
            port (str): Serial port name. Example: 'COM4'
            baud (int): Serial baud rate, default 9600.
        """
        if isinstance(port, str) == False:
            raise TypeError('port must be a string.')

        if isinstance(baud, int) == False:
            raise TypeError('Baud rate must be an integer.')

        self.port = port
        self.baud = baud

        # Initialize serial connection
        self.ser = serial.Serial(
            self.port, self.baud, timeout=0.5, xonxoff=False, rtscts=False, dsrdtr=False)
        self.ser.flushInput()
        self.ser.flushOutput()

    def Read(self, clean_end=True) -> str:
        """
        Read and decode data string from serial port.

        Args:
            clean_end (bool): Strip '\\r' and '\\n' characters from string. Common if used Serial.println() Arduino function. Default true

        Returns:
            (str): utf-8 decoded message.
        """
        self.ser.flushInput()
        bytesToRead = self.ser.readline()
        decodedMsg = bytesToRead.decode('utf-8')

        if clean_end == True:
            decodedMsg = decodedMsg.rstrip()  # Strip extra chars at the end

        return decodedMsg

    def Close(self) -> None:
        """Close serial connection."""
        self.ser.close()

"""Record data from serial port and return averaged result.
   Skips any individual read that fails (bad format, decode error, etc.)
   but raises serial.SerialException if the connection is lost."""
def RecordDataPt(ser: SerialPort) -> tuple:
    ax = ay = az = 0.0
    good_samples = 0
    while good_samples < AVG_MEAS:
        try:
            data = ser.Read().split(',')
            # Ensure we have exactly three floats
            if len(data) != 3:
                print(f"[WARN]: Skipping line - expected 3 values, got {len(data)}")
                continue
            ax_now = float(data[0])
            ay_now = float(data[1])
            az_now = float(data[2])
        except serial.SerialException as conn_err:
            # Real loss of connection – re-raise to be handled by caller
            raise SystemExit(f"[ERROR]: Serial connection lost: {conn_err}")
        except (ValueError, IndexError, UnicodeDecodeError) as parse_err:
            # Bad data or formatting – skip this sample
            print(f"[WARN]: Skipping faulty read: {parse_err}")
            continue
        except Exception as err:
            # Any other unexpected error – also skip
            print(f"[WARN]: Unexpected error during read: {err}")
            continue

        # Valid sample received
        ax += ax_now
        ay += ay_now
        az += az_now
        good_samples += 1

    return (ax / AVG_MEAS, ay / AVG_MEAS, az / AVG_MEAS)


"""Convert list to Pandas dataframe, then save as a text file."""
def List2DelimFile(mylist: list, filename: str, delimiter: str = ',', f_mode='a') -> None:
    df = pandas.DataFrame(mylist)
    df.to_csv(
        filename,  # path and filename
        sep=delimiter,
        mode=f_mode,
        header=False,  # no col. labels
        index=False  # no row numbers
    )

"""Record measurements only when user indicates that body is resting, saves to file each recording"""
def record_accel(serial, filename=ACCEL_FILENAME, delimiter=DELIM):
    for _ in range(MAX_MEAS):
        user = input('[INPUT]: Press <Enter> to take measurement or \'q\' to quit: ').lower()
        if user == 'q':
            serial.Close()
            print('[INFO]: Done.')
            return
        ax, ay, az = RecordDataPt(serial)
        magn = math.sqrt(ax**2 + ay**2 + az**2)
        print(f'[INFO]: Avgd Normalized Readings: {ax:.4f}, {ay:.4f}, {az:.4f} Magnitude: {magn:.4f}')
        data = [[ax, ay, az]]
        List2DelimFile(data, filename, delimiter=delimiter)
    print('[WARNING]: Reached max. number of datapoints')
    serial.Close()
    print('[INFO]: Done.')
        

def poll_key():
    """Return the key pressed if any, else None (non-blocking)."""
    if sys.platform == 'win32':
        import msvcrt
        if msvcrt.kbhit():
            return msvcrt.getch().decode('utf-8', errors='ignore').lower()
        return None
    else:
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
        return None

"""Record measurements continuously until user indicates to stop, saves to file each recording"""
def record_magno(serial, filename=MAGNO_FILENAME, delimiter=DELIM):
    print("[INFO]: Starting continuous magnetometer recording.")
    print("[INFO]: Press 'q' to stop recording.\n")
    while True:
        if 'q' == poll_key():
            break
        mx, my, mz = RecordDataPt(serial)
        magn = math.sqrt(mx**2 + my**2 + mz**2)
        # print(f'[INFO]: Avgd Readings: {mx:.4f}, {my:.4f}, {mz:.4f} Magnitude: {magn:.4f}')
        data = [[mx, my, mz]]
        print(data)
        List2DelimFile(data, filename, delimiter=delimiter)
    serial.Close()
    print('[INFO]: Done.')

def main():
    ser = SerialPort(SER_PORT, baud=SER_BAUD)

    print('[INFO]: Place sensor level and stationary on desk.')
    mode = input('[INPUT]: Type A to calibrate Accelerometer or M for magnetometer').lower()

    if mode == 'a':
        record_accel(serial=ser)
    elif mode == 'm':
        record_magno(serial=ser)
    


if __name__ == '__main__':
    main()
