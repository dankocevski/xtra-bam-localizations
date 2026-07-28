#!/usr/bin/env python

import numpy
import ephem
import healpy
import sys
import math
from scipy import optimize
import random

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.mlab as mlab
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.ticker import AutoMinorLocator
from matplotlib.colors import LogNorm




##########################################################################################

def shiftAxis(x):

    if hasattr(x,'__iter__') == False:
        x = [x]

    # Convert the x data from 0 to 360 scale to a +/- 180 scale
    for i in range(len(x)):
        if (x[i] <= 180):
            x[i] = -1 * x[i]
        if (x[i] > 180):
            x[i] = -1 * (x[i] - 360)

    return x


##########################################################################################

def unit_vector(vector):
    """ Returns the unit vector of the vector.  """

    return vector / numpy.linalg.norm(vector)


##########################################################################################

def getAngularSeperation(azimuth1, zenith1, azimuth2, zenith2):

    # Get the angular seperation
    x1 = numpy.sin(numpy.radians(zenith1)) * numpy.cos(numpy.radians(azimuth1))
    y1 = numpy.sin(numpy.radians(zenith1)) * numpy.sin(numpy.radians(azimuth1))
    z1 = numpy.cos(numpy.radians(zenith1))

    # Get the angular seperation
    x2 = numpy.sin(numpy.radians(zenith2)) * numpy.cos(numpy.radians(azimuth2))
    y2 = numpy.sin(numpy.radians(zenith2)) * numpy.sin(numpy.radians(azimuth2))
    z2 = numpy.cos(numpy.radians(zenith2))

    angular_seperation = angle_between_vectors([x1, y1, z1], [x2, y2, z2])

    return angular_seperation


##########################################################################################

def angle_between_vectors(v1, v2):
    """ Returns the angle in radians between vectors 'v1' and 'v2'::

            >>> angle_between((1, 0, 0), (0, 1, 0))
            1.5707963267948966
            >>> angle_between((1, 0, 0), (1, 0, 0))
            0.0
            >>> angle_between((1, 0, 0), (-1, 0, 0))
            3.141592653589793
    """
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)

    return numpy.degrees(numpy.arccos(numpy.clip(numpy.dot(v1_u, v2_u), -1.0, 1.0)))


##########################################################################################

def getAngularSeperationCelestial(ra1, dec1, ra2, dec2):

    d1 = numpy.radians(90.-dec2)
    d2 = numpy.radians(90.-dec1)
    d3 = numpy.radians(ra2-ra1)

    seperation = numpy.cos(d1) * numpy.cos(d2)
    seperation += numpy.sin(d1) * numpy.sin(d2) * numpy.cos(d3)
    seperation = numpy.degrees( numpy.arccos(seperation))

    return seperation # in degrees


##########################################################################################

def getDecimalDegFromDMS(degrees, minutes, seconds):

    # Make sure these are numbers
    degrees = float(degrees)
    minutes = float(minutes)
    seconds = float(seconds)

    decimalDegrees = degrees + float(minutes)/60 + float(seconds)/3600
    
    return decimalDegrees


##########################################################################################

def getDecimalDegFromPointing(pointing):

    # Extract the pointing information
    degrees = pointing.split(':')[0]
    minutes = pointing.split(':')[1]
    seconds = pointing.split(':')[2]

    decimalDegrees = getDecimalDegFromDMS(degrees, minutes, seconds)
    
    return decimalDegrees


##########################################################################################

def getDMS(decimalDegrees):

    degrees = int(decimalDegrees)
    minutes = int((decimalDegrees % degrees) * 60.)
    seconds = int((decimalDegrees % degrees) * 60. %  minutes * 60)

    dms = '%s:%s:%s' % (degrees, minutes, seconds)

    return dms


##########################################################################################

def getDetectorProperties(spacecraft):

    if spacecraft == 'XTRA':
        pointings = {'01': ('0:0:0','45:0:0'),   # (az, alt)
                    '02': ('45:0:0','45:0:0'),
                    '03': ('90:0:0','45:0:0'),
                    '04': ('135:0:0','45:0:0'),
                    '05': ('180:0:0','45:0:0'),
                    '06': ('225:0:0','45:0:0'),
                    '07': ('270:0:0','45:0:0'),
                    '08': ('315:0:0','45:0:0')}

        effective_areas = {}
        for detector in pointings:
            effective_areas[detector] = 425.0 

    elif spacecraft == 'Test':
        pointings = {'01': ('180:0:0','90:0:0')}
        effective_areas = {'01': 1}

    elif spacecraft == 'GBM':

        pointings = {'NAI_00': ('45:53:24', '20:34:47'),
                     'NAI_01': ('45:6:35', '45:18:36'),
                     'NAI_02': ('58:26:23', '90:12:35'),
                     'NAI_03': ('314:52:12', '45:14:24'),
                     'NAI_04': ('303:8:59', '90:16:11'),
                     'NAI_05': ('3:21:0', '89:47:24'),
                     'NAI_06': ('224:55:48', '20:25:47'),
                     'NAI_07': ('224:37:12', '46:10:47'),
                     'NAI_08': ('236:36:36', '89:58:11'),
                     'NAI_09': ('135:11:23', '45:32:59'),
                     'NAI_10': ('123:43:48', '90:25:12'),
                     'NAI_11': ('183:44:24', '90:19:11')}

        effective_areas = {}
        for detector in pointings:
            effective_areas[detector] = 1


    # Define the instrument pointing for a six sided cube
    elif spacecraft == 'Cube':

        pointings = {'01': ('0:0:0','0:0:0'),
                    '02': ('0:0:0','180:0:0'),
                    '03': ('0:0:0','90:0:0'),
                    '04': ('90:0:0','90:0:0'),
                    '05': ('180:0:0','90:0:0'),
                    '06': ('270:0:0','90:0:0')}

        effective_areas = {}
        for detector in pointings:
            effective_areas[detector] = 1

    # Define the instrument pointing for a six sided cube
    elif spacecraft == 'Cube2':

        # Define the instrument pointing for a five sided cube with four detectors pointing to zenith
        pointings = {'01': ('0:0:0','0:0:0'),
                    '02': ('0:0:0','90:0:0'),
                    '03': ('90:0:0','90:0:0'),
                    '04': ('180:0:0','90:0:0'),
                    '05': ('270:0:0','90:0:0')} 

        effective_areas = {}
        for detector in pointings:
            effective_areas[detector] = 3.2

    # Define the instrument pointing for a six sided cube
    elif spacecraft == 'Cube3':

        # Define the instrument pointing for a five sided cube with four detectors pointing to zenith
        pointings = {'01': ('0:0:0','0:0:0'),
                    '02': ('0:0:0','90:0:0'),
                    '03': ('90:0:0','90:0:0'),
                    '04': ('180:0:0','90:0:0'),
                    '05': ('270:0:0','90:0:0')} 

        effective_areas = {}
        for detector in pointings:
            effective_areas[detector] = 6.4

    elif spacecraft == 'Bia':

        pointings = {'01': ('30:0:0','55:0:0'),
                    '02': ('90:0:0','55:0:0'),
                    '03': ('150:0:0','55:0:0'),
                    '04': ('210:0:0','55:0:0'),
                    '05': ('270:0:0','55:0:0'),
                    '06': ('330:0:0','55:0:0'),
                    '07': ('0:0:0','0:0:0')}

        effective_areas = {}
        for detector in pointings:
            effective_areas[detector] = 1

    elif spacecraft == 'Sphere':

        pointings = {'01': ('0:0:0','0:0:0'),
                    '02': ('0:0:0','37:0:0'),
                    '03': ('72:0:0','37:0:0'),
                    '04': ('144:0:0','37:0:0'),
                    '05': ('216:0:0','37:0:0'),
                    '06': ('288:0:0','37:0:0'),
                    '07': ('36:0:0','63:0:0'),
                    '08': ('108:0:0','63:0:0'),
                    '09': ('180:0:0','63:0:0'),
                    '10': ('252:0:0','63:0:0'),
                    '11': ('324:0:0','63:0:0'),
                    '12': ('0:0:0','79:0:0'),
                    '13': ('72:0:0','79:0:0'),
                    '14': ('144:0:0','79:0:0'),
                    '15': ('216:0:0','79:0:0'),
                    '16': ('288:0:0','79:0:0')}

        effective_areas = {'01': 1,
                    '02': 1,
                    '03': 1,
                    '04': 1,
                    '05': 1,
                    '06': 1,
                    '07': 1,
                    '08': 1,
                    '09': 1,
                    '10': 1,
                    '11': 1,
                    '12': 1,
                    '13': 1,
                    '14': 1,
                    '15': 1,
                    '16': 1}

    elif spacecraft == 'BurstCube':

        pointings = {'01': ('60:0:0','10:0:0'),
                    '02': ('120:0:0','15:0:0'),
                    '03': ('180:0:0','20:0:0'),
                    '04': ('240:0:0','10:0:0')}

        effective_areas = {'01': 1,
                    '02': 1,
                    '03': 1,
                    '04': 1}

    else:
        print("Spacecraft geometry not found. Exiting.")


    return pointings, effective_areas


##########################################################################################

def cosineResponse(source_flux, theta, beta=1):

    # Calculate the cosine response
    value = numpy.cos(numpy.radians(theta))

    # Make sure we don't have any response from behind the instrument
    if value < 0:
        value = 0

    # Fold the source throgh the response
    source_counts = source_flux * value

    return source_counts


##########################################################################################

def simulateResponse(source_flux, theta, beta=1, effective_area=1, profile='cosine'):

    # Calculate the anglular response
    if 'cosine' in profile:
        angular_response = numpy.cos(numpy.radians(theta))

    # Make sure we don't have any response from behind the instrument
    if angular_response < 0:
        angular_response = 0

    # Fold the source through the response
    source_counts = source_flux * angular_response * effective_area

    return source_counts


##########################################################################################

def simulateSource(spacecraft, source_flux, t_int, azimuth_source, zenith_source, background_flux=1000, distance=2, visualize=True, save=False, verbose=False):

    # Get the spacecraft pointing
    pointings, effective_areas = getDetectorProperties(spacecraft)

    # Create the arrays to contain the data
    data = {}
    background = {}

    x_source = distance * numpy.sin(numpy.radians(zenith_source)) * numpy.cos(numpy.radians(azimuth_source))
    y_source = distance * numpy.sin(numpy.radians(zenith_source)) * numpy.sin(numpy.radians(azimuth_source))
    z_source = distance * numpy.cos(numpy.radians(zenith_source))

    # Plot the vector to the source
    if visualize == True:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(x_source, y_source, z_source, marker='*', s=50, color='darkred', facecolor='darkred')
        ax.quiver( 0, 0, 0, x_source, y_source, z_source, pivot='tail', arrow_length_ratio=0, color='darkred', linestyle='--', length=distance, alpha=0.5)
        ax.text(x_source, y_source, z_source-0.15, '  %.1f' % source_flux, size=10, zorder=1)

    # Create lists to separately store the azimuth and zenith pointing information
    azimuth_pointings = []
    zenith_pointings = []

    # Create a list to store the signal to noise ratios
    signalToNoiseRatios = []

    # Loop through each instrument and pass the data through the detector response
    for instrument in pointings:

        # Extract the instrument pointing
        pointing = pointings[instrument]
        effective_area = effective_areas[instrument]

        # Get the azimuth and zenith
        azimuth_pointing = getDecimalDegFromPointing(pointing[0])
        zenith_pointing = getDecimalDegFromPointing(pointing[1])

        # store the azimuth and zenith information
        azimuth_pointings.append(azimuth_pointing)
        zenith_pointings.append(zenith_pointing)

        # Calculate the cartesian coordinates of the pointing vector
        x = numpy.sin(numpy.radians(zenith_pointing)) * numpy.cos(numpy.radians(azimuth_pointing))
        y = numpy.sin(numpy.radians(zenith_pointing)) * numpy.sin(numpy.radians(azimuth_pointing))
        z = numpy.cos(numpy.radians(zenith_pointing))

        # Get the angular seperation
        angular_seperation = angle_between_vectors([x, y, z], [x_source, y_source, z_source])

        # Get the source intensity for this angular seperation
        source_counts = simulateResponse(source_flux, angular_seperation, profile='cosine', effective_area=effective_area) 
        source_counts = source_counts * t_int

        # Get the background counts
        background_counts = background_flux * effective_area * t_int

        # Calculate the signal to noise ratio. Note that source_counts is already background substracted
        signalToNoiseRatio = (source_counts / (background_counts**0.5))
        # signalToNoiseRatio = (source_counts / ((source_counts+background_counts)+background_counts)**0.5)      # RMfit definition of SNR = (S-B/SQRT(S+B))

        # Store the singal to noise ratio for this detector
        signalToNoiseRatios.append(signalToNoiseRatio)

        # Plot the pointing vector
        if visualize == True:
            ax.quiver( 0, 0, 0, x, y, z, pivot='tail', arrow_length_ratio=0.1, color='blue', linestyle='-', length=1, label=instrument)

            # Label the interaction
            ax.text(x, y, z, '  %s' % instrument, size=10, zorder=1)
            ax.text(x, y, z-0.15, '  %.1f' % (source_counts+background_counts), size=10, zorder=1)

            if verbose == True:
                print("Instrument: %s" % instrument)
                print(" - Angle: %s" % angular_seperation)
                print(" - Data: %.2f, %.2f" % (source_counts, background_counts))
                print(" - SNR: %.2f" % signalToNoiseRatio)  

        # Store the data
        data[instrument] = source_counts + background_counts

        # Store the background
        background[instrument] = background_counts

    # Get the maximum signal to noise
    snr_max = max(signalToNoiseRatios)

    if verbose == True:
        print("\nMaximum signal to noise ratio: %.2f" % snr_max)

    # Set the plot limits
    if visualize == True:
        ax.set_xlim3d(-1.5,1.5)
        ax.set_ylim3d(-1.5,1.5)
        ax.set_zlim3d(-1.5,1.5)

    # Save the figure
    if save == True:
        filename = '%s_Pointing.png' % spacecraft
        plt.savefig(filename, bbox_inches='tight', dpi=100)
        print("\nPlot saved to:\n%s" % filename)

    plt.show()

    return data, background, snr_max


##########################################################################################

def likelihoodRatio(data, background, source_counts, verbose=False):

    # Calculate the data and background sigma
    sigma_data = numpy.sqrt(data)
    sigma_background = numpy.sqrt(background)
    data_background_subtracted = data - background
    # sigma_data_background_subtracted = sigma_background**2 + source_counts + sigma_response**2 * source_flux**2

    # Probability of measuring the observed data, d, in the presence of a particular true signal (s != 0)
    p_H1 = (1.0 / (numpy.sqrt(2*numpy.pi) * sigma_data)) * numpy.exp(-1 * (data_background_subtracted - source_counts)**2 / (2 * sigma_data**2))

    # The probability of measuring the observed data in noise alone (s = 0)
    p_H0 = (1.0 / (numpy.sqrt(2*numpy.pi) * sigma_background)) * numpy.exp(-1 * (data_background_subtracted)**2 / (2 * sigma_background**2))

    # The likelihood ratio
    likelihood_ratio = p_H1/p_H0

    if verbose == True:
        print(numpy.sqrt(data))
        print(numpy.sqrt(background))
        print(data_background_subtracted)
        print(p_H1, p_H0)

    return likelihood_ratio


##########################################################################################

def logLikelihoodRatio(data, background, source_counts, verbose=False):

    # Calculate the data and background sigma
    sigma_data = numpy.sqrt(data)
    sigma_background = numpy.sqrt(background)
    data_background_subtracted = data - background

    # sigma_data_background_subtracted = sigma_background**2 + source_counts + sigma_response**2 * source_flux**2

    # The log-likelihood ratio equivelent to the likelihood ratio
    log_likelihood_ratio = numpy.log(sigma_background/sigma_data) + (data_background_subtracted**2)/(2*sigma_background**2) - ((data_background_subtracted-source_counts)**2)/(2*sigma_data**2)

    if verbose == True:
        print(numpy.sqrt(data))
        print(numpy.sqrt(background))
        print(data_background_subtracted)

    return log_likelihood_ratio


##########################################################################################

def likelihoodRatioProduct(data, background, source_flux, azimuth_source, zenith_source, verbose=False, spacecraft='Cube'):

    # Get the spacecraft pointing
    pointings, effective_areas = getDetectorProperties(spacecraft)

    # Create the inital likelihood ratio product
    likelihood_ratio_product = 1

    if verbose == True:
        print("\nSource intrinsic: %s" % source_flux)

    # Loop through each detector and get it's likelihood ratio and add it to the product of the likelihood ratios
    for instrument in data.keys():

        # Calculate the data and background sigma
        sigma_data = numpy.sqrt(data[instrument])
        sigma_background = numpy.sqrt(background[instrument])
        data_background_subtracted = data[instrument] - background[instrument]

        # Extract the instrument pointing
        pointing = pointings[instrument]

        # Get the azimuth and zenith pointings in decimal degrees
        azimuth_pointing = getDecimalDegFromPointing(pointing[0])
        zenith_pointing = getDecimalDegFromPointing(pointing[1])

        # Get the angular seperation
        angular_seperation = getAngularSeperation(azimuth_pointing, zenith_pointing, azimuth_source, zenith_source)

        # Calculate the response
        # source_counts = cosineResponse(source_flux, angular_seperation)
        source_counts = simulateResponse(source_flux, angular_seperation, profile='cosine', effective_area=effective_area)

        if verbose == True:
            print("\nInstrument: %s" % instrument)
            print("Angular seperation: %s " % angular_seperation)
            print("Source observed: %s " % source_counts)

        # Get the log-likelihood ratio
        likelihood_ratio = likelihoodRatio(data[instrument], background[instrument], source_counts, verbose=False)

        # Add the likelihood_ratio to the product
        likelihood_ratio_product = likelihood_ratio_product * likelihood_ratio

        if verbose == True:
            print("\nlogLR: %s" % likelihood_ratio_product)

    return likelihood_ratio_product


##########################################################################################

def logLikelihoodRatioSum(data, background, source_flux, azimuth_source, zenith_source, verbose=False, spacecraft='Cube'):

    # Get the spacecraft pointing
    pointings, effective_areas = getDetectorProperties(spacecraft)

    # Create the inital log likelihood ratio product
    log_likelihood_ratio_sum = 0

    if verbose == True:
        print("\nSource intrinsic: %s" % source_flux)

    # Loop through each detector and get it's likelihood ratio and add it to the sum of the log likelihood ratios
    for instrument in data.keys():

        # Calculate the data and background sigma
        sigma_data = numpy.sqrt(data[instrument])
        sigma_background = numpy.sqrt(background[instrument])
        data_background_subtracted = data[instrument] - background[instrument]

        # Extract the instrument pointing
        pointing = pointings[instrument]

        # Extract the instrument effective area
        effective_area = effective_areas[instrument]

        # Get the azimuth and zenith pointings in decimal degrees
        azimuth_pointing = getDecimalDegFromPointing(pointing[0])
        zenith_pointing = getDecimalDegFromPointing(pointing[1])

        # Get the angular seperation
        angular_seperation = getAngularSeperation(azimuth_source, zenith_pointing, azimuth_pointing, zenith_source)

        # Calculate the response
        source_counts = simulateResponse(source_flux, angular_seperation, profile='cosine', effective_area=effective_area)

        if verbose == True:
            print("\nInstrument: %s" % instrument)
            print("Angular seperation: %s " % angular_seperation)
            print("Source observed: %s " % source_counts)

        # Get the log-likelihood ratio
        log_likelihood_ratio = logLikelihoodRatio(data[instrument], background[instrument], source_counts, verbose=False)

        # Add the log_likelihood_ratio to the sum
        log_likelihood_ratio_sum = log_likelihood_ratio_sum + log_likelihood_ratio

        if verbose == True:
            print("\nlogLR: %s" % log_likelihood_ratio)

    return log_likelihood_ratio_sum


##########################################################################################

def estimateSourceIntensity(data, background, azimuth_max, zenith_max):

    # Find the minimum of the -1 * likelihood ratio sum
    source_intensity_max = optimize.fmin(lambda source_intensity: -logLikelihoodRatioSum(data, background, source_intensity, azimuth_max, zenith_max), 0)[0]

    print("Source intensity (best): %s" % source_intensity_max)

    return source_intensity_max


##########################################################################################

def localizeSource(data, background, source_flux, nside=128, visualize=True, markerSize=50, resolution=1, useHealPix=False, spacecraft='Cube', save=True):

    log_likelihood_ratios = []
    likelihood_ratio_products = []

    # Warning: undeveloped
    if useHealPix == True:
        
        # Creata a range of azimuth and zenith values
        ipixels = numpy.arange(healpy.nside2npix(nside))
        theta, phi  = healpy.pixelfunc.pix2ang(nside, ipixels, nest=True)

        # Make sure everything is in degrees
        azimuth_range = numpy.degrees(phi)
        zenith_range = numpy.degrees(theta)

        total_pixels = len(ipixels)
        pixel_number = 1.0

        log_likelihood_ratios_map = numpy.zeros(shape=((len(azimuth_range)),len(zenith_range)))

        print("\nScanning sky positions...")

        # Loop through each sky position and calculate the log likelihood ratio summed over all detectors 
        for azimuth, zenith in zip(azimuth_range, zenith_range):

            # Get the log likelihood ratio sum for this sky position
            log_likelihood_ratio_sum = logLikelihoodRatioSum(data, background, source_flux, azimuth, zenith, verbose=False, spacecraft=spacecraft)

            # Store the log likelihood ratio sum for this sky position
            log_likelihood_ratios.append(log_likelihood_ratio_sum)
            log_likelihood_ratios_map[index[0], index[1]] = log_likelihood_ratio_sum

            sys.stdout.write("Progress: %d%%   \r" % (pixel_number/total_pixels * 100) )
            sys.stdout.flush()

            pixel_number = pixel_number + 1.0

        # Make sure everything is a numpy array
        log_likelihood_ratios = numpy.array(log_likelihood_ratios)


    else:

        # Create a range of azimuth and zenith values (full range)
        azimuth_range = numpy.linspace(0,360,int(360/resolution))
        zenith_range = numpy.linspace(0,180,int(180/resolution))

        # Create a range of azimuth and zenith values (truncated range)
        # azimuth_range = numpy.linspace(0,90,int(90/resolution))
        # zenith_range = numpy.linspace(0,90,int(90/resolution))

        # Creata a 2D grid of azimuth and zenith values
        azimuth_grid, zenith_grid = numpy.meshgrid(azimuth_range, zenith_range)
        positions = numpy.vstack([azimuth_grid.ravel(),zenith_grid.ravel()])
        positions = positions.T

        # Creata a range of azimuth and zenith index values
        azimuth_index = numpy.arange(0, len(azimuth_range))
        zenith_index = numpy.arange(0, len(zenith_range))

        # Creata a 2D grid of azimuth and zenith index values
        azimuth_index_grid, zenith_index_grid = numpy.meshgrid(azimuth_index, zenith_index)
        indices = numpy.vstack([azimuth_index_grid.ravel(),zenith_index_grid.ravel()])
        indices = indices.T

        # Create a 2D grid to store the log_likelihood_ratios for which to produce 2D contours
        log_likelihood_ratios_map = numpy.zeros(shape=(int(360/resolution),int(180/resolution)))
        # log_likelihood_ratios_map = numpy.zeros(shape=(int(90/resolution),int(90/resolution)))
        log_likelihood_ratios = []

        total_pixels = len(positions)
        pixel_number = 1.0

        print("\nScanning sky positions...")

        # Loop through each sky position and calculate the log likelihood ratio summed over all detectors 
        for position, index in zip(positions, indices):

            # Extract the azimuth and zenith angles
            azimuth = position[0]
            zenith = position[1]

            # Get the log likelihood ratio sum for this sky position
            log_likelihood_ratio_sum = logLikelihoodRatioSum(data, background, source_flux, azimuth, zenith, verbose=False, spacecraft=spacecraft)

            # Store the log likelihood ratio sum for this sky position
            log_likelihood_ratios.append(log_likelihood_ratio_sum)
            log_likelihood_ratios_map[index[0], index[1]] = log_likelihood_ratio_sum

            sys.stdout.write("Progress: %d%%   \r" % (pixel_number/total_pixels * 100) )
            sys.stdout.flush()

            pixel_number = pixel_number + 1.0


    # Map the log likelihood ratio
    azimuth_max, zenith_max, localization_error = extractLocalization(log_likelihood_ratios, log_likelihood_ratios_map, markerSize=markerSize, save=save, visualize=visualize, resolution=resolution)


    return azimuth_max, zenith_max, localization_error


##########################################################################################

def extractLocalization(data, data_map, markerType='.', markerSize=25, maxValue=None, save=False, visualize=True, resolution=1, surface_plot=True):

    # Create a range of azimuth and zenith values (full range)
    azimuth_range = numpy.linspace(0,360,int(360/resolution))
    zenith_range = numpy.linspace(0,180,int(180/resolution))

    # Create a range of azimuth and zenith values (truncated range)
    # azimuth_range = numpy.linspace(,int(90/resolution))
    # zenith_range = numpy.linspace(0,90,int(90/resolution))

    # Creata a 2D grid of azimuth and zenith values
    azimuth_grid, zenith_grid = numpy.meshgrid(azimuth_range,zenith_range)
    positions = numpy.vstack([azimuth_grid.ravel(),zenith_grid.ravel()])
    azimuth = positions[0]
    zenith = positions[1]

    # Set the confidence interval to use
    # loglikestep = 2.30    # 68%
    loglikestep = 4.61     # 90%
    # loglikestep = 5.99    # 95% (2 sigma, check here for more info http://seal.web.cern.ch/seal/documents/minuit/mnerror.pdf)

    maxTS = numpy.max(data_map)
    dTS = [maxTS-loglikestep]

    if visualize == True and surface_plot == True:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(azimuth_grid, zenith_grid, data_map.T, cmap='jet', edgecolor='none')
        ax.contour(azimuth_grid, zenith_grid, data_map.T, dTS, linewidths = 0.5, linestyles='-')
        plt.show() 

    # Plot the azimuth, zenith, and log likelihood ratio data
    if visualize == True:
        figure = plt.figure(figsize=(15,8))
        ax = figure.add_subplot(111)
        plt.scatter(azimuth, zenith, c=data, marker=markerType, s=markerSize, edgecolor='none', vmax=maxValue)
           
    contourObj = plt.contour(azimuth_grid, zenith_grid, data_map.T, dTS, linewidths = 0.5, linestyles='-')


    if visualize == False:
        plt.close()        
    else:
        ax.clabel(contourObj, inline=1, fontsize=10)



    index_max = numpy.argmax(data)
    azimuth_max = azimuth[index_max]
    zenith_max = zenith[index_max]

    try:
        points = contourObj.collections[0].get_paths()[0]
    except:
        print("\nUnable to localize source. Exiting.")
        return numpy.nan, numpy.nan, numpy.nan

    vertices = points.vertices
    azimuth_localization = vertices[:,0]
    zenith_localization = vertices[:,1]

    angular_seperations = []
    for azimuth, zenith in zip(azimuth_localization, zenith_localization):
        angle = getAngularSeperation(azimuth, zenith, azimuth_max, zenith_max)
        angular_seperations.append(angle)

    print("\n\nSource Localization:")
    print("azimuth = %s, zenith = %s" % (azimuth_max, zenith_max))
    print("Median localization error (90%%): %.2f deg +/- %.2f" % (numpy.median(angular_seperations), numpy.std(angular_seperations)))

    localization_error = numpy.median(angular_seperations)

    if visualize == True:
        ax.scatter(azimuth_max, zenith_max, marker='+')

        ax.set_xlabel('Azimuth')
        ax.set_ylabel('Zenith')

        ax.set_xlim(0, 360)
        ax.set_ylim(180, 0)

        ax.set_aspect('equal')

        if save == True:
            filename = 'Localization.png'
            plt.savefig(filename, bbox_inches='tight', dpi=100)
            print("\nPlot saved to:\n%s" % filename)

        plt.show()

    plt.close('all)')

    return azimuth_max, zenith_max, localization_error


##########################################################################################

def mapLogLR_healpix(data, markerType='.', markerSize=25, maxValue=None):

    figure = plt.figure(figsize=(15,8))
    ax = figure.add_subplot(111)

    nside = healpy.npix2nside(len(data))

    ipixels = numpy.arange(healpy.nside2npix(nside))
    theta, phi  = healpy.pixelfunc.pix2ang(nside, ipixels, nest=True)

    azimuth = numpy.degrees(phi)
    zenith = 180-numpy.degrees(theta)

    plt.scatter(azimuth, zenith, c=numpy.array(data).astype(float), marker=markerType, s=markerSize, edgecolor='none', vmax=maxValue)


    # Create a theta and phi grid
    phi_grid   = numpy.linspace(0, 2*numpy.pi, 360)    
    theta_grid = numpy.linspace(numpy.pi, 0, 180)

    # Create a mesh grid of phi and theta values and calculate the grid_map
    phi_mesh, theta_mesh = numpy.meshgrid(phi_grid, theta_grid)
    grid_pix = healpy.ang2pix(nside, theta_mesh, phi_mesh, nest=True)
    data_map = data[grid_pix]

    azimuth_grid = numpy.degrees(phi_grid)
    zenith_grid = 180-numpy.degrees(theta_grid)

    # azimuth_grid = phi_grid
    # zenith_grid = theta_grid-90

    # loglikestep = 2.30    # 68%
    loglikestep = 4.61     # 90%
    # loglikestep = 5.99    # 95% (2 sigma, check here for more info http://seal.web.cern.ch/seal/documents/minuit/mnerror.pdf)

    maxTS = max(data)
    dTS = [maxTS-loglikestep]

    contourObj = plt.contour(azimuth_grid, zenith_grid, data_map, dTS, linewidths = 0.5, linestyles='-')

    ax.clabel(contourObj, inline=1, fontsize=10)

    index_max = numpy.argmax(data)
    azimuth_max = azimuth[index_max]
    zenith_max = zenith[index_max]

    points = contourObj.collections[0].get_paths()[0]
    vertices = points.vertices
    azimuth_localization = vertices[:,0]
    zenith_localization = vertices[:,1]

    # angle = getAngularSeperation(azimuth_localization, zenith_localization, azimuth_max, zenith_max)
    # print angle

    angular_seperations = []
    for azimuth, zenith in zip(azimuth_localization, zenith_localization):
        angle = getAngularSeperation(azimuth_localization, zenith_localization, azimuth_max, zenith_max)
        angular_seperations.append(angle)
        print(angle)

    print("azimuth_localization:")
    print(azimuth_localization)
    print("zenith_localization:")
    print(zenith_localization)


    print("\n\nSource Localization:")
    print("azimuth = %s, zenith = %s" % (azimuth_max, zenith_max))
    print("ra = %s, dec = %s" % (azimuth_max, zenith_max))
    print("Median localization error (90%%): %.2f deg +/- %.2f" % (numpy.median(angular_seperations), numpy.std(angular_seperations)))

    localization_error = numpy.median(angular_seperations)


    plt.scatter(azimuth_max, zenith_max, marker='+')

    plt.xlabel('Azimuth')
    plt.ylabel('Zenith')

    plt.xlim(0, 360)
    plt.ylim(180, 0)

    plt.show()


##########################################################################################

def plotMollview(lonCenter=180, flip='astro', projection='aitoff', system='fk5', StretchFactor=1, gridColor='gray', RAs=None, Decs=None, data=None, markerType='.', \
    markerSize=10, axisbg='white', maxValue=None, plotContours=True, visualize=True):

    # Open the figure and set the projection to aitoff
    figure = plt.figure(figsize=(15,8))
    ax = figure.add_subplot(111, projection='aitoff', adjustable='box', frame_on=True, axisbg=axisbg)

    # Add a grid
    ax.grid(True, color=gridColor)

    # Hide the x-axis
    # ax.axes.xaxis.set_ticklabels([])
    labels = [item.get_text() for item in ax.get_xticklabels()]

    if 'astro' in flip:
        for index in range(len(labels)):
            labels[index] = u'%s\u00B0' % (330-(index*30))
        ax.set_xticklabels(labels)

    if 'geo' in flip:
        for index in range(len(labels)):
            labels[index] = u'%s\u00B0' % (30+index*30)
        ax.set_xticklabels(labels)

    # Force the aspect ratio to be 2:1
    ax.set_aspect(0.5)

    # Create a theta and phi grid
    phi_grid   = numpy.linspace(0, 2*numpy.pi, 360)    
    theta_grid = numpy.linspace(numpy.pi, 0, 180)

    # Create the coordinate grid
    RA_grid = numpy.linspace(0, 360, 360)
    Dec_grid = numpy.linspace(-90, 90, 180)

    # Convert the RA to a +/- 180 scale
    RA_grid = shiftAxis(RA_grid)

    # Flip the axis if geo is the desired scheme
    if 'geo' in flip:
        RA_grid = numpy.flipud(RA_grid)

    # Convert the radians
    RA_grid = numpy.radians(RA_grid)
    Dec_grid = numpy.radians(Dec_grid)

    nside = healpy.npix2nside(len(data))

    # Create a mesh grid of phi and theta values and calculate the grid_map
    phi_mesh, theta_mesh = numpy.meshgrid(phi_grid, theta_grid)
    grid_pix = healpy.ang2pix(nside, theta_mesh, phi_mesh, nest=True)
    data_map = data[grid_pix]

    # Roll the RA grid so that longCenter is at the center of the plot
    RA_grid = numpy.roll(RA_grid, lonCenter)

    colorManager = plt.cm.get_cmap('RdYlBu')

    # Overplot data
    if visualize == True:
        if RAs is not None and Decs is not None:

            if data is not None:
                scatterplot = plt.scatter(numpy.radians(180-RAs), numpy.radians(Decs), c=numpy.array(data).astype(float), marker=markerType, s=markerSize, edgecolor='none', vmax=maxValue)

                # Add a color bar and change the label format and text accordingly
                colorBarObject = plt.colorbar(scatterplot, orientation='horizontal', pad=0.1, aspect=25, shrink=0.7, ax=ax)                                
                colorBarObject.set_label(r'log likelihood ratio', size=10)

                # Change the label size
                colorBarObject.ax.tick_params(labelsize=10) 

    if plotContours == True:

        # loglikestep = 2.30    # 68%
        loglikestep = 4.61     # 90%
        # loglikestep = 5.99    # 95% (2 sigma, check here for more info http://seal.web.cern.ch/seal/documents/minuit/mnerror.pdf)

        maxTS = max(data)
        dTS = [maxTS-loglikestep]

        contourObj = plt.contour(RA_grid, Dec_grid, data_map, dTS, linewidths = 0.25)

        points = contourObj.collections[0].get_paths()[0]
        vertices = points.vertices
        x = vertices[:,0]
        y = vertices[:,1]

        phi_localization = numpy.degrees(x)+180
        theta_localization = numpy.degrees(y)+90

        index_max = numpy.argmax(data)

        ipixels = numpy.arange(healpy.nside2npix(nside))
        theta, phi  = healpy.pixelfunc.pix2ang(nside, ipixels, nest=True)

        theta_max = numpy.degrees(theta[index_max])
        phi_max = numpy.degrees(phi[index_max])

        angular_seperations = []
        for phi, theta in zip(phi_localization, theta_localization):
            angle = getAngularSeperation(phi, theta-90, phi_max, theta_max-90)
            angular_seperations.append(angle)

        print("\n\nSource Localization:")
        print("phi = %s, theta = %s" % (phi_max, theta_max))
        print("ra = %s, dec = %s" % (phi_max, (theta_max-90)))
        print("Median localization error (90%%): %.2f deg +/- %.2f" % (numpy.median(angular_seperations), numpy.std(angular_seperations)))

        localization_error = numpy.median(angular_seperations)

    # Plot the coordinate grid
    plt.grid(True)
    plt.show()

    plt.close('all')

    return phi_max, theta_max, localization_error


##########################################################################################

def simulateAltAzPopulation(numberOfSources, spacecraft, source_intensity=500, background_flux=1000, zenith_horizon=116, resolution=1, visualize=False):

    azimuth_random = numpy.random.random(numberOfSources) * 360
    zenith_random = numpy.random.random(numberOfSources) * zenith_horizon

    numberOfOccultedSources = 0

    positions = []
    localization_errors = []

    for azimuth, zenith in zip(azimuth_random, zenith_random):

        if zenith > zenith_horizon:
            numberOfOccultedSources = numberOfOccultedSources + 1
            continue

        else:
        
            data, background = simulateSource(spacecraft, source_intensity, azimuth, zenith, background_flux=background_flux, save=False, visualize=False)

            azimuth_max, zenith_max, localization_error = localizeSource(data, background, 500, nside=64, useHealPix=False, markerSize=50, spacecraft='Bia', visualize=visualize, resolution=resolution)

            positions.append([azimuth_max, zenith_max])
            localization_errors.append(localization_error)

    return positions, localization_errors 


##########################################################################################

def simulatePopulation_SNR(maxSNR, spacecraft, SNR_step=1, background_flux=1000, zenith=89.5, azimuth=180, resolution=2, visualize=False):

    # signalToNoiseRatios = numpy.arange(SNR_step,maxSNR+SNR_step,SNR_step)
    signalToNoiseRatios = numpy.logspace(0,numpy.log10(maxSNR), num=25)


    signals = (signalToNoiseRatios * (background_flux**0.5))

    localization_errors = []

    for signal in signals:


        # Generate the data
        data, background = simulateSource(spacecraft, signal, azimuth, zenith, background_flux=background_flux, save=False, visualize=False)

        SNRs = []
        for detector in data:
            SNR.append((data[detector]) / (background[detector]**0.5))

        print("Generating SNR")

        # Get the localization and error
        azimuth_max, zenith_max, localization_error = localizeSource(data, background, signal, nside=64, useHealPix=False, markerSize=50, spacecraft=spacecraft, visualize=False, resolution=resolution)

        localization_errors.append(localization_error)

    return signals, signalToNoiseRatios, localization_errors


##########################################################################################

def simulatePopulation(spacecraft, source_flux_min=100, source_flux_max=10000, N=25, background_flux=1000, zenith=90, azimuth=180, resolution=2, visualize=False):

    # signalToNoiseRatios = numpy.arange(SNR_step,maxSNR+SNR_step,SNR_step)
    source_fluxes = numpy.logspace(numpy.log10(source_flux_min),numpy.log10(source_flux_max), num=N)

    localization_errors = []
    SNRs = []

    for source_flux in source_fluxes:

        print("\nGenerating source flux = %s" % source_flux)

        # Generate the data
        data, background, snr_max = simulateSource(spacecraft, source_flux, azimuth, zenith, background_flux=background_flux, save=False, visualize=False)

        # Store the maximum signal to noise
        SNRs.append(snr_max)
        print("Maximum observed SNR = %.2f" % snr_max)

        # Get the localization and error
        azimuth_max, zenith_max, localization_error = localizeSource(data, background, source_flux, nside=64, useHealPix=False, markerSize=50, spacecraft=spacecraft, visualize=False, resolution=resolution)

        # Store the localization error
        localization_errors.append(localization_error)


    return source_fluxes, SNRs, localization_errors


##########################################################################################

def simulatePopulation_logNlogS(spacecraft, N=1000, visualize=False):

    import BAM_Positons_Error_Regions as bam

    bg_flux_l2 = 4.0    # counts cm^-2 s^-1
    t_long = 4.096      # Trigger integrations
    slope = 1           # logN-S slope

    # Get a distribution of source fluxes following a logN-logS distribution with slope 1.0 (i.e. N(>S) ~ S^-1)
    source_fluxes = bam.sample_peak_flux(N, slope=slope)  # ph cm^-2 s^-1

    localization_errors = []
    SNRs = []

    for source_flux in source_fluxes:

        print("\nGenerating source flux = %s" % source_flux)

        azimuth_source = numpy.random.uniform(0,360)
        zenith_source = numpy.random.uniform(0,180)

        if zenith_source > 135:
            print("Source is occulted. Skipping.")
            continue

        # Generate the data
        data, background, snr_max = simulateSource(spacecraft, source_flux, t_long, azimuth_source, zenith_source, background_flux=bg_flux_l2, save=False, visualize=False)

        # Store the maximum signal to noise
        SNRs.append(snr_max)
        print("Maximum observed SNR = %.2f" % snr_max)

        # Get the localization and error
        azimuth_max, zenith_max, localization_error = localizeSource(data, background, source_flux, nside=64, useHealPix=False, markerSize=50, spacecraft=spacecraft, visualize=False, resolution=1)

        # Store the localization error
        localization_errors.append(localization_error)


    return source_fluxes, SNRs, localization_errors
