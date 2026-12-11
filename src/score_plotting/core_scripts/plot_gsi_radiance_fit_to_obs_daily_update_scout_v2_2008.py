#!/usr/bin/env python

""" wrapper to make the 'radiance_daily' figures for stream 2008;
dates are set in src/score_plotting/plot_config.yaml
"""

from score_plotting.core_scripts import plot_stream

def main():
    plot_stream.run('radiance_daily', '2008')

if __name__=='__main__':
    main()
