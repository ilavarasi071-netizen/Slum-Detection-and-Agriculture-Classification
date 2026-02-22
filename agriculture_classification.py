// ---------- Robust ROI handling ----------
var area;
if (typeof roi !== 'undefined') {
  // you drew and imported a polygon called roi
  area = roi;
} else if (typeof geometry !== 'undefined') {
  // you drew and imported but it was named geometry
  area = geometry;
} else {
  // fallback: default rectangle (example: Chennai area)
  area = ee.Geometry.Rectangle([79.8, 12.8, 80.3, 13.3]);
  print('No drawn ROI found. Draw a polygon on the map and click Import (or edit these coords).');
}

// ---------- Sentinel-2 data (cloud filtered median) ----------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(area)
  .filterDate('2024-01-01', '2024-12-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  .median()
  .clip(area);

// ---------- Indices ----------
var ndvi = s2.normalizedDifference(['B8','B4']).rename('NDVI');     // vegetation
var ndbi = s2.normalizedDifference(['B11','B8']).rename('NDBI');    // built-up
var slumProxy = ndbi.subtract(ndvi).rename('SLUM_PROXY');

// ---------- Visualization ----------
var rgbVis = {min:0, max:3000, bands:['B4','B3','B2']};
Map.centerObject(area, 11);
Map.addLayer(s2, rgbVis, 'Sentinel-2 RGB');
Map.addLayer(ndvi, {min:0, max:1, palette:['brown','yellow','green']}, 'NDVI');
Map.addLayer(ndbi, {min:-0.5, max:0.5, palette:['blue','white','red']}, 'NDBI');
Map.addLayer(slumProxy, {min:-1, max:1, palette:['white','yellow','red']}, 'Slum-likelihood (proxy)');

// Optional: WorldCover cropland reference
var wc = ee.Image('ESA/WorldCover/v200/2021');
var cropland = wc.eq(40).selfMask();
Map.addLayer(cropland, {palette:['#00FF00']}, 'WorldCover Cropland (ref)');
