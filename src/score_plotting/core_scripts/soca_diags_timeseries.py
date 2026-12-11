"""Read SOCA diagnostics metrics from score-db and group them into time series.

get_data_frame() requests experiment metric records with score_db_base.handle_request and
drops duplicate records. SOCADiagsTimeSeries selects the records of one experiment and one
metric; its build() method groups their values and valid times by statistic, satellite, level
and sensor.
"""

from datetime import datetime

from score_db import score_db_base

import warnings

def extract_unique_stats(strings, satnames=set(), levels=set()):
    """Return the sorted unique metric name parts, satellite names and levels.

    Each string is split on '_'. Strings with at least two parts contribute their first,
    second, third and last parts; for 'mean_seaSurfaceTemperature_avhrr_ombg' these are
    'mean', 'seaSurfaceTemperature', 'avhrr' and 'ombg'. The third part is '' for a string
    with only two parts.

    Parameters:
        strings: iterable of metric names.
        satnames: satellite names, sorted with key=str; [None] is used if empty.
        levels: levels, sorted with key=str; [None] is used if empty.

    Returns:
        A list of six sorted lists: the first, second, third and last name parts, the
        satellite names and the levels.
    """
    # Create sets to store unique values in the second and last positions
    first_position_set = set()
    second_position_set = set()
    third_position_set = set()
    last_position_set = set()
        
    # Iterate over the set of strings
    for s in strings:
        parts = s.split('_')
        
        # Add the second and last elements to their respective sets
        if len(parts) > 1:  # Ensure there are at least 2 parts,
            first_position_set.add("_".join(parts[0:1]))
            second_position_set.add('_'.join(parts[1:2]))
            third_position_set.add("_".join(parts[2:3]))
            last_position_set.add(parts[-1])
    
    # Convert sets to sorted lists to maintain a consistent order
    first_position_list = sorted(list(first_position_set))
    second_position_list = sorted(list(second_position_set))
    third_position_list = sorted(list(third_position_set))
    last_position_list = sorted(list(last_position_set))
    
    if len(satnames) > 0:
        satname_list = sorted(list(satnames), key=str)
    else:
        satname_list = [None]
        
    if len(levels) > 0:
        level_list = sorted(list(levels), key=str)
    else:
        level_list = [None]
    
    # Combine the two lists into a 2D array (list of lists)
    unique_positions = [first_position_list, second_position_list, third_position_list, last_position_list, satname_list, level_list]
    
    return unique_positions

def get_data_frame(experiment_list,
                   metric_list,
                   region='global',
                   start_date='1979-01-01 00:00:00',
                   stop_date='2026-01-01 00:00:00'):
    """Request experiment metric records from the score-db application.

    The request dictionary is submitted with score_db_base.handle_request as an
    'expt_metrics' GET request. It filters on the exact experiment names, metric type names
    and region name, and on time_valid from start_date to stop_date (datestr_format
    '%Y-%m-%d %H:%M:%S'), ordered by time_valid. The returned records are sorted in place by
    expt_name, name, sat_short_name, level, region_name, time_valid, usage and created_at.
    Of the records that share all of these columns except created_at, only the last one
    after sorting (the latest created_at) is kept.

    Parameters:
        experiment_list: experiment names.
        metric_list: metric type names, e.g. 'mean_seaSurfaceTemperature_avhrr_ombg'.
        region: region name, e.g. 'global', 'nh' or 'sh'.
        start_date, stop_date: time_valid range as '%Y-%m-%d %H:%M:%S' strings.

    Returns:
        The de-duplicated records DataFrame (db_action_response.details['records']).
    """
    
    request_dict = {
        'db_request_name': 'expt_metrics',
        'method': 'GET',
        'params': {
            'datestr_format': '%Y-%m-%d %H:%M:%S',
            'filters': {
                'experiment':{
                    'name': {
                        'exact': experiment_list
                    },
                },
                'metric_types': {
                    'name': {
                        'exact': metric_list
                    },
                },
                'regions': {
                    'name': {
                        'exact': [region]
                    }
                },
                'time_valid': {
                    'from': start_date,
                    'to': stop_date
                }
            },
            'ordering': [{'name': 'time_valid', 'order_by': 'asc'}]
        }
    }

    db_action_response = score_db_base.handle_request(request_dict)    
    data_frame = db_action_response.details['records']
    
    # sort by timestamp, created at
    data_frame.sort_values(by=['expt_name',
                               'name',
                               'sat_short_name',
                               'level',
                               'region_name',
                               'time_valid',
                               'usage',
                               'created_at'], 
                               inplace=True)

    # remove duplicate data
    data_frame.drop_duplicates(subset=['expt_name',
                                       'name',
                                       'sat_short_name',
                                       'level',
                                       'region_name',
                                       'time_valid',
                                       'usage'], 
                               keep='last', inplace=True)
    
    return data_frame

class SOCADiagsTimeSeries(object):
    """Time series of one SOCA metric of one experiment.

    The records are selected from a given data frame or requested from score-db (see
    __init__); build() groups their values and valid times by statistic, satellite, level
    and sensor.
    """
    def __init__(self,
                 start_date,
                 stop_date,
                 data_frame=None,
                 input_data_frame=False,
                 experiment_name = '3dvar_coupledreanl_scoutrun_1979streamv1_test',
                 select_metric_types = True,
                 metric_types='%',
                 experiment_id=None,
                ):
        """Select or request the records of one experiment and one metric.

        If input_data_frame is True and metric_types is a string, the rows of data_frame
        whose expt_name is experiment_name and whose name is metric_types are selected, and
        the dates are not used. Otherwise the records are requested with get_data_frame() for
        [experiment_name] and [metric_types] from start_date to stop_date (region 'global').
        init_datetime is set to the time the object is created.

        Parameters:
            start_date, stop_date: time_valid range of the database request.
            data_frame: records to select from when input_data_frame is True.
            input_data_frame: select from data_frame instead of requesting the records.
            experiment_name: experiment (expt_name) to select.
            select_metric_types, experiment_id: stored as attributes; not used by this class.
            metric_types: metric name (name) to select.
        """
        self.init_datetime = datetime.now()
        self.experiment_name = experiment_name
        self.select_metric_types = select_metric_types
        self.metric_types = metric_types
        self.experiment_id = experiment_id
        if input_data_frame and type(self.metric_types) == str:
            self.data_frame = data_frame[(
                data_frame['expt_name'] == self.experiment_name) &            
                (data_frame['name'] == self.metric_types)]
        
        else:
            self.data_frame = get_data_frame(
                [self.experiment_name],
                [self.metric_types],
                start_date=start_date,
                stop_date=stop_date)
        
    def build(self, qc_threshold=0):
        """Group the selected values and valid times by statistic, satellite, level and sensor.

        timestamp_dict and value_dict get one key for every combination of the metric name
        parts (see extract_unique_stats), sat_short_name values and levels in data_frame,
        formatted as f'{stat}_{variable}_{sat_short_name}_{level}_{stage}', where stage is
        the last name part (e.g. 'ombg' or 'ObsError'). Each key maps every
        metric_instrument_name to a list. For each row of experiment_name whose usage matches
        qc_threshold and whose third name part is its metric_instrument_name, time_valid is
        appended to timestamp_dict and value to value_dict, in data frame order.
        sensorlabel_dict maps each sensor label to 0, -1, -2, ... in order of first appearance.

        Parameters:
            qc_threshold: None selects usage 'noQC' and 0 selects 'effectiveQC_eq_0'. Any
                other value selects 'effectiveQC_lt_x' and warns ('plotting not supported
                for nonzero QC thresholds') for rows that do not match.
        """
        self.unique_stat_list = extract_unique_stats(
                                            set(self.data_frame['name']),
                                            satnames=set(self.data_frame['sat_short_name']),
                                            levels=set(self.data_frame['level']))
        
        self.timestamp_dict = dict()
        self.value_dict = dict()
        for i, stat_name in enumerate(self.unique_stat_list[0]):
            for j, var_name in enumerate(self.unique_stat_list[1]):
                for k, soca_stage in enumerate(self.unique_stat_list[3]):
                    for l, satname in enumerate(self.unique_stat_list[4]):
                        for m, level in enumerate(self.unique_stat_list[5]):
                            self.timestamp_dict[f'{stat_name}_{var_name}_{satname}_{level}_{soca_stage}'] = dict()
                            self.value_dict[f'{stat_name}_{var_name}_{satname}_{level}_{soca_stage}'] = dict()
                
        for key in self.value_dict.keys():
            for instrument_name in set(self.data_frame.metric_instrument_name):
                sensor_label = f'{instrument_name}'
                self.timestamp_dict[key][sensor_label] = list()
                self.value_dict[key][sensor_label] = list()        
        
        self.sensorlabel_dict = dict()
        yval = 0            
        
        if qc_threshold is None:
            usage_match = 'noQC'
        elif qc_threshold == 0:
            usage_match = 'effectiveQC_eq_0'
        else:
            usage_match = 'effectiveQC_lt_x'
        
        for row in self.data_frame.itertuples():
            metric_name_parts = row.name.split('_')
            if metric_name_parts[2] == row.metric_instrument_name and row.expt_name == self.experiment_name and row.usage == usage_match:
                #TODO: add support for nonzero QC values
                
                stat_name = '_'.join(metric_name_parts[0:2])
                soca_stage = metric_name_parts[-1]
                satname = row.sat_short_name
                level = row.level
                
                stat_label = f'{stat_name}_{satname}_{level}_{soca_stage}'
                
                sensor_label = f'{row.metric_instrument_name}'
                timestamp = row.time_valid
                
                value = row.value

                self.timestamp_dict[stat_label][sensor_label].append(timestamp)
                self.value_dict[stat_label][sensor_label].append(value)
                
                if not sensor_label in self.sensorlabel_dict.keys():
                    self.sensorlabel_dict[sensor_label] = yval
                    yval -= 1
        
            elif usage_match == 'effectiveQC_lt_x':
                warnings.warn('plotting not supported for nonzero QC thresholds')
        
    def print_init_time(self):
        """Print the date and time at which this object was created."""
        print("SOCADiagsTimeSeries object init date and time: ",
              f"{self.init_datetime}")