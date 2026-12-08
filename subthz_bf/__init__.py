"""
subthz_bf: transmit beamforming architecture crossover at sub-THz.

Analog, subarray-hybrid, fully-connected hybrid and fully-digital transmitters
compared on achievable sum rate per watt per relative cost unit, on a static
channel and under blockage, misalignment and rain.
"""

__version__ = "1.3.0"

from . import (physics, itu, channel, precoders, distortion, hardware, arrays,
               evaluate, availability, studies)
