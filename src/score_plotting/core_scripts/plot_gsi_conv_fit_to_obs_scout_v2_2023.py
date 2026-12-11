#!/usr/bin/env python

""" wrapper to make the 'conv' figures for stream 2023;
dates are set in src/score_plotting/plot_config.yaml
"""

from score_plotting.core_scripts import plot_stream

def main():
    plot_stream.run('conv', '2023')

if __name__=='__main__':
    main()
