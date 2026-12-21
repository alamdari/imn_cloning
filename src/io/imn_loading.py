import gzip
import json


def read_imn(filepath):
    user_imns = {}
    imn_filedata = gzip.GzipFile(filepath, 'r')
    for row in imn_filedata:
        if len(row) <= 1:
            print('(skipping an empty IMN...)')
            continue
        
        imn = json.loads(row)
        uid = imn['uid']
        del imn['uid']
        if len(imn.keys()) != 0:
            # Extract key information for mobility cloning
            # At the present, only locations and real trips info
            imn_cloning = { 
                'locations': { loc: {
                    'coordinates': imn['location_prototype'][loc],
                    'frequency': imn['location_features'][loc]['loc_support']
                    } for loc in imn['location_prototype'].keys() },
                'trips': [(str(imn['traj_location_from_to'][ii][0]),  # origin location
                           str(imn['traj_location_from_to'][ii][1]),  # destination
                           imn['tid_se_times'][ii][0],           # start time
                           imn['tid_se_times'][ii][1],           # end time
                          ) for ii,_ in imn['traj_location_from_to'].items()],
                # IMN builder frequency-sorts locations: '0' = home, '1' = work.
                'home': '0',
                'work': '1',
            }                
            user_imns[uid] = imn_cloning
    return user_imns
