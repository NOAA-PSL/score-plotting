from datetime import datetime
import warnings

import numpy as np

from score_db import score_db_base

def extract_unique_stats(strings):
    # Create sets to store unique values in the second and last positions
    second_position_set = set()
    last_position_set = set()
    
    # Iterate over the set of strings
    for s in strings:
        parts = s.split('_')
        
        # Add the second and last elements to their respective sets
        if len(parts) > 1: #and parts[-1] != 'None':  # Ensure there are at least 2 parts, 
            second_position_set.add('_'.join(parts[1:-2]))
            last_position_set.add(parts[-1])
    
    # Convert sets to sorted lists to maintain a consistent order
    second_position_list = sorted(list(second_position_set))
    last_position_list = sorted(list(last_position_set))
    
    # Combine the two lists into a 2D array (list of lists)
    unique_positions = [second_position_list, last_position_list]
    
    return unique_positions

def get_data_frame(experiment_list,
                   array_metric_list,
                   start_date='1979-01-01 00:00:00',
                   stop_date='2026-01-01 00:00:00',
                   select_sat_name=False,
                   sat_name=None):
    """request from the score-db application experiment data
    Database requests are submitted via score-db with a request dictionary
    """
    request_dict = {
        'db_request_name': 'expt_array_metrics',
        'method': 'GET',
        'params': {'filters':
                      {'experiment':{
                          'experiment_name':
                              {'exact':
                                 experiment_list}
                             },
                       'regions': {
                                        'name': {
                                            'exact': ['global']
                                        },
                                    },

                       'time_valid': {
                                        'from': start_date,
                                        'to': stop_date,
                                    },
                                },
                   'ordering': [ {'name': 'time_valid', 'order_by': 'asc'}]
               }
    
    }

    request_dict['params']['filters']['array_metric_types'] = {
        'name': {'exact': array_metric_list}
    }

    if select_sat_name:
        request_dict['params']['filters']['sat_meta'] = {
            'sat_name': {'exact': sat_name}
        }

    db_action_response = score_db_base.handle_request(request_dict)    
    data_frame = db_action_response.details['records']

    # sort by timestamp, created at
    data_frame.sort_values(by=['expt_name',
                               'metric_name',
                               'sat_short_name',
                               'time_valid',
                               'created_at'], 
                               inplace=True)

    # remove duplicate data
    data_frame.drop_duplicates(subset=['expt_name',
                                       'metric_name',
                                       'sat_short_name',
                                       'time_valid'], 
                               keep='last', inplace=True)
                               
    return data_frame

class GSIStatsTimeSeries(object):
    def __init__(self,
                 start_date,
                 stop_date,
                 data_frame=None,
                 input_data_frame=False,
                 experiment_name = 'scout_run_v1',
                select_array_metric_types = True,
                array_metric_types='%',
                select_sat_name = False,
                sat_name = None,
                experiment_id=None,
                ):
        """Download metrics data for given experiment name
        """
        self.init_datetime = datetime.now()
        self.experiment_name = experiment_name
        self.select_array_metric_types = select_array_metric_types
        self.array_metric_types = array_metric_types
        self.select_sat_name = select_sat_name
        self.sat_name = sat_name
        self.experiment_id = experiment_id
        if input_data_frame and type(self.array_metric_types) == str:
            self.data_frame = data_frame[(
                data_frame['expt_name'] == self.experiment_name) &            
                (data_frame['metric_name'] == self.array_metric_types)]
        
        else:
            self.data_frame = get_data_frame(
                [self.experiment_name],
                [self.array_metric_types],
                start_date=start_date,
                stop_date=stop_date,
                select_sat_name=self.select_sat_name,
                sat_name=self.sat_name)
        
    def build(self, all_channel_max=False, all_channel_mean=False, by_channel=True):
        self.unique_stat_list = extract_unique_stats(
                                            set(self.data_frame['metric_name']))
        
        self.timestamp_dict = dict()
        self.value_dict = dict()
        for i, stat_name in enumerate(self.unique_stat_list[0]):
            for j, gsi_stage in enumerate(self.unique_stat_list[1]):
                self.timestamp_dict[f'{stat_name}_GSIstage_{gsi_stage}'] = dict()
                self.value_dict[f'{stat_name}_GSIstage_{gsi_stage}'] = dict()
                
        for key in self.value_dict.keys():
            for sat_short_name in set(self.data_frame.sat_short_name):
                for instrument_name in set(
                                    self.data_frame.metric_instrument_name):
                    sensor_label = f'{sat_short_name}_{instrument_name}'
                    
                    self.timestamp_dict[key][sensor_label] = list()
                    self.value_dict[key][sensor_label] = list()
        
        self.sensorlabel_dict = dict()
        yval = 0
        for row in self.data_frame.itertuples():
            metric_name_parts = row.metric_name.split('_')

            if metric_name_parts[0] == row.metric_instrument_name and row.expt_name == self.experiment_name:
                stat_name = '_'.join(metric_name_parts[1:-2])
                gsi_stage = metric_name_parts[-1]
                
                stat_label = f'{stat_name}_GSIstage_{gsi_stage}'
                
                sensor_label = f'{row.sat_short_name}_{row.metric_instrument_name}'
                timestamp = row.time_valid
                
                if all_channel_mean and all_channel_max:
                    warnings.warn("got both channel mean and max, returning "
                                  "mean")
                    value = np.mean(row.value)
                elif all_channel_mean:
                    try:
                        value = np.mean(row.value)
                    except TypeError:
                        value = np.nan
                elif all_channel_max:
                    try:
                        value = np.max(row.value)
                    except TypeError:
                        value = np.nan
                elif by_channel: 
                    value = row.value

                self.timestamp_dict[stat_label][sensor_label].append(timestamp)
                self.value_dict[stat_label][sensor_label].append(value)
                
                if not sensor_label in self.sensorlabel_dict.keys():
                    self.sensorlabel_dict[sensor_label] = yval
                    yval -= 1

    def flatten(self):
        self.unique_stat_list = extract_unique_stats(
                                            set(self.data_frame['metric_name']))
        
        self.timestamp_dict = dict()
        self.timelabel_dict = dict()
        self.value_dict = dict()
        
        
        self.sensorlabel_list = list()
        self.statlabel_list = list()
        yval = 0
        for row in self.data_frame.itertuples():
            metric_name_parts = row.metric_name.split('_')

            if metric_name_parts[0] == row.metric_instrument_name and metric_name_parts[-1] != 'None':
                stat_name = '_'.join(metric_name_parts[1:-2])
                gsi_stage = metric_name_parts[-1]
                
                stat_label = f'{stat_name}_GSIstage_{gsi_stage}'
                
                sensor_label = f'{row.sat_short_name}_{row.metric_instrument_name}'
                timestamp = row.time_valid
                time_label = '%02d-%02d-%04d' % (row.time_valid.month,
                                             row.time_valid.day,
                                             row.time_valid.year,)
                
                value = np.nansum([np.nan if v is None else v for v in row.value]) #flatten to one total

                # Check if stat_label exists in timestamp_dict
                if stat_label not in self.timestamp_dict:
                    self.timestamp_dict[stat_label] = {}  # Create the first level dictionary for stat_label

                # Check if sensor_label exists under stat_label in timestamp_dict
                if sensor_label not in self.timestamp_dict[stat_label]:
                    self.timestamp_dict[stat_label][sensor_label] = []  # Create an empty list for sensor_label

                # Check if stat_label exists in timelabel_dict
                if stat_label not in self.timelabel_dict:
                    self.timelabel_dict[stat_label] = {}  # Create the first level dictionary for stat_label

                # Check if sensor_label exists under stat_label in timelabel_dict
                if sensor_label not in self.timelabel_dict[stat_label]:
                    self.timelabel_dict[stat_label][sensor_label] = []  # Create an empty list for sensor_label
                
                # Check if stat_label exists in timelabel_dict
                if stat_label not in self.value_dict:
                    self.value_dict[stat_label] = {}  # Create the first level dictionary for stat_label

                # Check if sensor_label exists under stat_label in timelabel_dict
                if sensor_label not in self.value_dict[stat_label]:
                    self.value_dict[stat_label][sensor_label] = []  # Create an empty list for sensor_label

                #print(gsi_stage, stat_name, sensor_label, time_label, value)
                self.timestamp_dict[stat_label][sensor_label].append(timestamp)
                self.timelabel_dict[stat_label][sensor_label].append(time_label)
                self.value_dict[stat_label][sensor_label].append(value)
                
                if not sensor_label in self.sensorlabel_list:
                    self.sensorlabel_list.append(sensor_label)
                
                if not stat_label in self.statlabel_list:
                    self.statlabel_list.append(stat_label)
        
                #print(gsi_stage, stat_name, sensor_label, self.sensorlabel_dict[sensor_label])


    def flatten_by_channel(self, channel_list):
        self.unique_stat_list = extract_unique_stats(
                                            set(self.data_frame['metric_name']))
        
        self.timestamp_dict = dict()
        self.timelabel_dict = dict()
        self.value_dict = dict()
        
        self.sensorlabel_list = list()
        self.statlabel_list = list()
        self.channel_list = list()
        yval = 0
        for row in self.data_frame.itertuples():
            metric_name_parts = row.metric_name.split('_')

            if metric_name_parts[0] == row.metric_instrument_name and metric_name_parts[-1] != 'None':
                stat_name = '_'.join(metric_name_parts[1:-2])
                gsi_stage = metric_name_parts[-1]
                
                stat_label = f'{stat_name}_GSIstage_{gsi_stage}'
                
                sensor_label = f'{row.sat_short_name}_{row.metric_instrument_name}'
                timestamp = row.time_valid
                time_label = '%02d-%02d-%04d' % (row.time_valid.month,
                                             row.time_valid.day,
                                             row.time_valid.year,)
                
                for i, channel in enumerate(row.array_index_values):
                    if channel_list is not None and channel not in channel_list: 
                        continue 

                    value = np.nan if row.value[i] is None else row.value[i]

                    # Check if stat_label exists in timestamp_dict
                    if stat_label not in self.timestamp_dict:
                        self.timestamp_dict[stat_label] = {}  # Create the first level dictionary for stat_label

                    # Check if sensor_label exists under stat_label in timestamp_dict
                    if sensor_label not in self.timestamp_dict[stat_label]:
                        self.timestamp_dict[stat_label][sensor_label] = {}  # Second level dictionary

                    #Check if channel 
                    if channel not in self.timestamp_dict[stat_label][sensor_label]:
                        self.timestamp_dict[stat_label][sensor_label][channel] = [] #Empty list for channel level values

                    # Check if stat_label exists in timelabel_dict
                    if stat_label not in self.timelabel_dict:
                        self.timelabel_dict[stat_label] = {}  # Create the first level dictionary for stat_label

                    # Check if sensor_label exists under stat_label in timelabel_dict
                    if sensor_label not in self.timelabel_dict[stat_label]:
                        self.timelabel_dict[stat_label][sensor_label] = {}  # Second level dictionary

                    if channel not in self.timelabel_dict[stat_label][sensor_label]:
                        self.timelabel_dict[stat_label][sensor_label][channel] = [] #Empty list for channel level values
                    
                    # Check if stat_label exists in timelabel_dict
                    if stat_label not in self.value_dict:
                        self.value_dict[stat_label] = {}  # Create the first level dictionary for stat_label

                    # Check if sensor_label exists under stat_label in timelabel_dict
                    if sensor_label not in self.value_dict[stat_label]:
                        self.value_dict[stat_label][sensor_label] = {}  # Second level dictionary

                    if channel not in self.value_dict[stat_label][sensor_label]:
                        self.value_dict[stat_label][sensor_label][channel] = []  # Empty list for channel level values  

                    self.timestamp_dict[stat_label][sensor_label][channel].append(timestamp)
                    self.timelabel_dict[stat_label][sensor_label][channel].append(time_label)
                    self.value_dict[stat_label][sensor_label][channel].append(value)
                    
                    if not sensor_label in self.sensorlabel_list:
                        self.sensorlabel_list.append(sensor_label)
                    
                    if not stat_label in self.statlabel_list:
                        self.statlabel_list.append(stat_label)

                    if not channel in self.channel_list:
                        self.channel_list.append(channel)
        
    def print_init_time(self):
        print("GSIStatsTimeSeries object init date and time: ",
              f"{self.init_datetime}") 
