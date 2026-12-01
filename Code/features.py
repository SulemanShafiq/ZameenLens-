"""Five new location and agency features (Feature Set B).

All values are learned from the training data only and then applied to the
test data, so no information leaks from the test set.
"""
import re
import numpy as np
from sklearn.neighbors import BallTree
from sklearn.cluster import KMeans

SOCIETY = ['dha', 'bahria', 'askari', 'gulberg', 'model town', 'wapda town',
           'johar town', 'society', 'housing', 'town', 'city', 'garden', 'valley']
COMMERCIAL = ['commercial', 'market', 'plaza', 'bazar', 'bazaar', 'blue area',
              'main boulevard', 'mall road', 'saddar']
SECTOR = re.compile(r'^[A-Za-z]-?\d{1,2}(-\d)?$')

NEW_COLS = ['density_1km', 'micro_market', 'has_agency', 'agency_listings', 'area_category']


def area_category(loc):
    """Rule-based location type: commercial, planned_sector, society or other."""
    s = str(loc).lower().strip()
    if any(k in s for k in COMMERCIAL):
        return 'commercial'
    if SECTOR.match(s):
        return 'planned_sector'
    if any(k in s for k in SOCIETY):
        return 'society'
    return 'other'


def add_new_features(train, test, radius_km=1.0, n_clusters=30):
    """Add the five new features to the train and test tables."""
    train, test = train.copy(), test.copy()
    R = 6371.0  # Earth radius in km

    # 1) density_1km: number of training listings within 1 km
    c_tr = np.radians(train[['latitude', 'longitude']].values)
    c_te = np.radians(test[['latitude', 'longitude']].values)
    tree = BallTree(c_tr, metric='haversine')
    r = radius_km / R
    train['density_1km'] = tree.query_radius(c_tr, r=r, count_only=True) - 1  # minus the listing itself
    test['density_1km'] = tree.query_radius(c_te, r=r, count_only=True)

    # 2) micro_market: KMeans clusters on latitude/longitude (fitted on train only)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train['micro_market'] = km.fit_predict(train[['latitude', 'longitude']]).astype(str)
    test['micro_market'] = km.predict(test[['latitude', 'longitude']]).astype(str)

    # 3) has_agency
    for d in (train, test):
        d['has_agency'] = d['agency'].notna().astype(int)

    # 4) agency_listings: number of training listings of the same agency
    counts = train['agency'].value_counts()
    train['agency_listings'] = train['agency'].map(counts).fillna(0)
    train.loc[train['agency'].notna(), 'agency_listings'] -= 1  # minus the listing itself
    test['agency_listings'] = test['agency'].map(counts).fillna(0)

    # 5) area_category
    for d in (train, test):
        d['area_category'] = d['location'].apply(area_category)

    return train, test
